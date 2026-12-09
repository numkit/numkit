#include <keel/core.h>
#include <keel/number.h>
#include <keel/format.h>
#include <keel/hash_map.h>
#include <keel/utf8.h>
#include <numkit/core/parser.hpp>
#include "engine/stack_guard.hpp"
#include <numkit/value/error.hpp>

namespace numkit {

Parser::NestingGuard::NestingGuard(Parser &parser)
    : p(parser)
{
    // Watermark before the depth limit: on small-stack hosts (WASM
    // workers) the descent can exhaust the stack before the fixed
    // 200-level limit fires — refuse with a diagnostic either way.
    StackGuard::check("parser");
    if (++p.nestingDepth_ > MAX_NESTING_DEPTH) {
        auto msg = keel::format(
            "Parse error at line {} col {}: Expression or block nesting exceeds maximum supported depth ({})",
            p.current().line, p.current().col, MAX_NESTING_DEPTH);
        throw numkit::Error(msg.c_str());
    }
}

// ============================================================
// Конструктор
// ============================================================

Parser::Parser(keel::ArrayRef<Token> tokens)
{
    tokens_.reserve(tokens.size() + 1);
    for (const auto &tok : tokens)
        tokens_.push_back(tok.clone());
    if (tokens_.empty() || tokens_.back().type != TokenType::END_OF_INPUT) {
        Token eof;
        eof.type = TokenType::END_OF_INPUT;
        eof.value.clear();
        eof.line = tokens_.empty() ? 1 : tokens_.back().line;
        eof.col = 0;
        tokens_.push_back(keel::move(eof));
    }
    // Skip past any leading COMMENT tokens so current() never returns
    // one. The advance() helper maintains this invariant from here on.
    skipPastComments();
}

Parser::Parser(keel::Array<Token> &&tokens)
    : tokens_(keel::move(tokens))
{
    if (tokens_.empty() || tokens_.back().type != TokenType::END_OF_INPUT) {
        Token eof;
        eof.type = TokenType::END_OF_INPUT;
        eof.value.clear();
        eof.line = tokens_.empty() ? 1 : tokens_.back().line;
        eof.col = 0;
        tokens_.push_back(keel::move(eof));
    }
    // Skip past any leading COMMENT tokens so current() never returns
    // one. The advance() helper maintains this invariant from here on.
    skipPastComments();
}

// ============================================================
// Навигация по токенам
// ============================================================

Parser::SourceLoc Parser::loc() const
{
    return {current().line, current().col};
}

// Single chokepoint for forward motion through the token stream.
// After advancing pos_ by one, skip past any COMMENT tokens — they
// are pure lexical metadata for downstream tools (script-graph viewer,
// formatters), not part of script grammar.
void Parser::advance()
{
    if (pos_ < tokens_.size()) ++pos_;
    skipPastComments();
}

void Parser::skipPastComments()
{
    while (pos_ < tokens_.size() && tokens_[pos_].type == TokenType::COMMENT)
        ++pos_;
}

const Token &Parser::current() const
{
    if (pos_ >= tokens_.size())
        return tokens_.back();
    return tokens_[pos_];
}

const Token &Parser::peekToken(keel::i32 off) const
{
    // COMMENT-aware lookahead: COMMENT tokens are transparent at the
    // parser level so peekToken(1) returns the next *real* token,
    // not the comment between current and next. Negative offsets do
    // the mirrored skip-backwards.
    keel::i64 p = keel::as<keel::i64>(pos_);
    if (off == 0) {
        if (p < 0 || p >= keel::as<keel::i64>(tokens_.size())) return tokens_.back();
        return tokens_[keel::as<keel::usize>(p)];
    }
    const keel::i32 dir   = (off > 0) ? 1 : -1;
    const keel::i32 steps = (off > 0) ? off : -off;
    for (keel::i32 s = 0; s < steps; ++s) {
        do {
            p += dir;
            if (p < 0 || p >= keel::as<keel::i64>(tokens_.size()))
                return tokens_.back();
        } while (tokens_[keel::as<keel::usize>(p)].type == TokenType::COMMENT);
    }
    return tokens_[keel::as<keel::usize>(p)];
}

bool Parser::isAtEnd() const
{
    return current().type == TokenType::END_OF_INPUT;
}

bool Parser::check(TokenType t) const
{
    return current().type == t;
}

bool Parser::match(TokenType t)
{
    if (check(t)) {
        advance();
        return true;
    }
    return false;
}

Token Parser::consume(TokenType t, keel::StringRef msg)
{
    if (check(t)) {
        Token result = tokens_[pos_].clone();
        advance();
        return result;
    }
    if (msg.empty()) {
        keel::String err = keel::format(
            "Parse error at line {} col {}: expected token type {}, got '{}'",
            current().line, current().col, keel::as<keel::i32>(t), current().value);
        throw numkit::Error(err.c_str());
    }
    keel::String err = keel::format(
        "Parse error at line {} col {}: expected {}, got '{}'",
        current().line, current().col, msg, current().value);
    throw numkit::Error(err.c_str());
}

void Parser::skipNewlines()
{
    while (!isAtEnd()
           && (check(TokenType::NEWLINE) || check(TokenType::SEMICOLON) || check(TokenType::COMMA)))
        advance();
}

void Parser::skipTerminators()
{
    while (!isAtEnd()
           && (check(TokenType::NEWLINE) || check(TokenType::SEMICOLON) || check(TokenType::COMMA)))
        advance();
}

bool Parser::consumeStmtTerminator(ASTNode &node)
{
    if (check(TokenType::SEMICOLON) || check(TokenType::COMMA)) {
        // Record the terminator's position into the node BEFORE
        // advancing past it. endCol = col + 1 because col is the
        // 1-indexed position OF the terminator char; we want the
        // column one past it (so a slice [startCol, endCol) includes
        // the terminator).
        const Token &tok = current();
        node.endLine = tok.line;
        node.endCol  = tok.col + 1;
        bool isSemi  = tok.type == TokenType::SEMICOLON;
        advance();
        return isSemi;
    }
    return false;
}

bool Parser::isTerminator(std::initializer_list<TokenType> terminators) const
{
    auto cur = current().type;
    for (auto t : terminators) {
        if (cur == t)
            return true;
    }
    return false;
}

// ============================================================
// FIX #2: Полноценный парсинг числовых литералов
// Обрабатывает hex (0x), binary (0b), octal (0o), подчёркивания
// ============================================================

keel::f64 Parser::parseDouble(keel::StringRef text, keel::i32 line, keel::i32 col)
{
    // Убираем подчёркивания и суффикс i/j (для мнимых)
    keel::String clean;
    clean.reserve(text.size());
    for (char c : text) {
        if (c != '_')
            clean.push_back(c);
    }

    // Убрать суффикс i/j (IMAG_LITERAL)
    if (!clean.empty() && (clean.back() == 'i' || clean.back() == 'j'))
        clean.pop_back();

    auto throwInvalid = [&]() -> void {
        keel::String err = keel::format(
            "Invalid number literal '{}' at line {} col {}", text, line, col);
        throw numkit::Error(err.c_str());
    };

    if (clean.empty()) {
        throwInvalid();
    }

    // Binary: 0b...
    if (clean.size() > 2 && clean[0] == '0' && (clean[1] == 'b' || clean[1] == 'B')) {
        keel::StringRef digits = clean.substr(2);
        if (digits.empty() || digits[0] == '-' || digits[0] == '+')
            throwInvalid();
        auto res = keel::parse_u64(digits, 2);
        if (!res.is_ok())
            throwInvalid();
        return keel::as<keel::f64>(res.value());
    }

    // Octal: 0o...
    if (clean.size() > 2 && clean[0] == '0' && (clean[1] == 'o' || clean[1] == 'O')) {
        keel::StringRef digits = clean.substr(2);
        if (digits.empty() || digits[0] == '-' || digits[0] == '+')
            throwInvalid();
        auto res = keel::parse_u64(digits, 8);
        if (!res.is_ok())
            throwInvalid();
        return keel::as<keel::f64>(res.value());
    }

    // Hex: 0x...
    if (clean.size() > 2 && clean[0] == '0' && (clean[1] == 'x' || clean[1] == 'X')) {
        keel::StringRef digits = clean.substr(2);
        if (digits.empty() || digits[0] == '-' || digits[0] == '+')
            throwInvalid();
        auto res = keel::parse_u64(digits, 16);
        if (!res.is_ok())
            throwInvalid();
        return keel::as<keel::f64>(res.value());
    }

    // Decimal / scientific floating-point literal
    auto res = keel::parse_f64(clean);
    if (!res.is_ok())
        throwInvalid();
    return res.value();
}

// ============================================================
// Точка входа
// ============================================================

namespace {

// End-less function files (`function main ... function sub1 ... function sub2 ...`)
// have no `end` keywords separating sibling subfunctions, so parseFunctionDef's
// parseBlock({KW_END}) parses subsequent `function` definitions inside the first
// function's body block. Because an end-less function cannot own nested functions,
// hoist any FUNCTION_DEF children out of end-less functions into sibling top-level
// declarations (recursing along end-less chains).
void hoistEndlessSubfunctions(ASTNode *fn, keel::Array<ASTNodePtr> &out)
{
    if (!fn || fn->type != NodeType::FUNCTION_DEF || fn->endLine != 0 || fn->children.empty())
        return;
    ASTNode *body = fn->children[0].get();
    if (!body || body->type != NodeType::BLOCK)
        return;
    keel::Array<ASTNodePtr> kept;
    keel::Array<ASTNodePtr> hoisted;
    kept.reserve(body->children.size());
    for (auto &c : body->children) {
        if (c && c->type == NodeType::FUNCTION_DEF) {
            hoisted.push_back(keel::move(c));
        } else {
            kept.push_back(keel::move(c));
        }
    }
    body->children = keel::move(kept);
    for (auto &sib : hoisted) {
        ASTNode *sibPtr = sib.get();
        out.push_back(keel::move(sib));
        if (sibPtr->endLine == 0)
            hoistEndlessSubfunctions(sibPtr, out);
    }
}

} // namespace

ASTNodePtr Parser::parse()
{
    auto [ln, cl] = loc();
    auto block = makeNode(NodeType::BLOCK, ln, cl);
    skipNewlines();
    while (!isAtEnd()) {
        auto stmt = parseStatement();
        if (stmt) {
            ASTNode *stmtPtr = stmt.get();
            block->children.push_back(keel::move(stmt));
            if (stmtPtr->type == NodeType::FUNCTION_DEF && stmtPtr->endLine == 0)
                hoistEndlessSubfunctions(stmtPtr, block->children);
        }
        skipNewlines();
    }

    // Check for duplicate function definitions
    keel::HashMap<keel::String, keel::i32> funcNames;
    for (auto &child : block->children) {
        if (child && child->type == NodeType::FUNCTION_DEF) {
            if (const keel::i32 *firstLine = funcNames.get(child->strValue)) {
                keel::String err = keel::format(
                    "Duplicate function '{}' (first defined at line {}, redefined at line {})",
                    child->strValue, *firstLine, child->line);
                throw numkit::Error(err.c_str());
            }
            funcNames.put(child->strValue.clone(), child->line);
        }
    }

    return block;
}

// ============================================================
// Statements
// ============================================================

ASTNodePtr Parser::parseStatement()
{
    NestingGuard guard(*this);
    const bool firstStatement = (stmtOrdinal_ == 0);
    ++stmtOrdinal_;
    switch (current().type) {
    case TokenType::KW_FUNCTION:
        return parseFunctionDef();
    case TokenType::KW_CLASSDEF: {
        // classdef is only legal as the first construct of a
        // file — a script with statements before it (or any classdef
        // nested in a block) is an "Illegal use of reserved keyword"
        // parse error, not a silently-ignored block
        // (bugs/opened/lang/classdef-mid-script-silent.md).
        if (!firstStatement) {
            auto [ln, cl] = loc();
            keel::String err = keel::format(
                "Illegal use of reserved keyword \"classdef\" at line {} col {}", ln, cl);
            throw numkit::Error(err.c_str());
        }
        return parseClassDef();
    }
    case TokenType::KW_IF:
        return parseIf();
    case TokenType::KW_FOR:
        return parseFor();
    case TokenType::KW_WHILE:
        return parseWhile();
    case TokenType::KW_SWITCH:
        return parseSwitch();
    case TokenType::KW_TRY:
        return parseTryCatch();
    case TokenType::KW_GLOBAL:
    case TokenType::KW_PERSISTENT:
        return parseGlobalPersistent();
    case TokenType::KW_BREAK: {
        auto [ln, cl] = loc();
        auto node = makeNode(NodeType::BREAK_STMT, ln, cl);
        advance();
        consumeStmtTerminator(*node);  // record `;` / `,` pos for graph view
        skipTerminators();
        return node;
    }
    case TokenType::KW_CONTINUE: {
        auto [ln, cl] = loc();
        auto node = makeNode(NodeType::CONTINUE_STMT, ln, cl);
        advance();
        consumeStmtTerminator(*node);
        skipTerminators();
        return node;
    }
    case TokenType::KW_RETURN: {
        // return does not accept an expression — simply returns from the function
        auto [ln, cl] = loc();
        auto node = makeNode(NodeType::RETURN_STMT, ln, cl);
        advance();
        consumeStmtTerminator(*node);
        skipTerminators();
        return node;
    }
    default:
        return parseExpressionStatement();
    }
}

// ============================================================
// Command-style calls
//
// Calls without parentheses:
//   clear all          →  clear('all')
//   grid on            →  grid('on')
//   format long        →  format('long')
//   cd /path/to/dir    →  cd('/path/to/dir')
//   load data.mat x y  →  load('data.mat','x','y')
//   disp hello         →  disp('hello')
//
// Правило: IDENTIFIER на позиции statement, за которым на той же
// строке следует токен-аргумент (IDENTIFIER, STRING, NUMBER, …)
// без оператора/скобки между ними.
//
// Представление в AST: COMMAND_CALL
//   strValue   = имя функции
//   children[] = аргументы (STRING_LITERAL)
// ============================================================

bool Parser::isCommandStyleCall() const
{
    if (current().type != TokenType::IDENTIFIER)
        return false;

    const Token &next = peekToken(1);
    if (next.type == TokenType::STAR && next.line == current().line
        && (current().value == "clear" || current().value == "clearvars"
            || current().value == "who" || current().value == "whos"))
        return true;

    // Command args may START with a glued '-' or '/': `which -all sin`,
    // `cd /path`, `web -broswer http://…` (the fieldtest corpus idiom).
    // Distinguished from binary expressions (`x - 1`, `a / b`, `C1-sqrt(C2)`,
    // `N/2`) by requiring whitespace between the command head and the
    // operator AND the operand being glued to the operator.
    if (next.type == TokenType::MINUS || next.type == TokenType::SLASH) {
        const keel::i32 headEnd = current().endCol > 0 ? current().endCol
                                                 : current().col + keel::as<keel::i32>(current().value.size());
        const Token &operand = peekToken(2);
        const keel::i32 nextEnd = next.endCol > 0 ? next.endCol
                                            : next.col + keel::as<keel::i32>(next.value.size());
        return next.line == current().line
            && next.col > headEnd
            && operand.line == next.line
            && operand.col == nextEnd
            && (operand.type == TokenType::IDENTIFIER
                || operand.type == TokenType::NUMBER
                || operand.type == TokenType::STRING
                || operand.type == TokenType::DQSTRING);
    }

    // Relative path in command form: e.g. `load ../sampleEEGdata` or `load ./foo`
    if (next.type == TokenType::DOT || next.type == TokenType::DOT_SLASH
        || next.type == TokenType::DOT_BACKSLASH) {
        const keel::i32 headEnd = current().endCol > 0 ? current().endCol
                                                 : current().col + keel::as<keel::i32>(current().value.size());
        const Token &operand = peekToken(2);
        const keel::i32 nextEnd = next.endCol > 0 ? next.endCol
                                            : next.col + keel::as<keel::i32>(next.value.size());
        return next.line == current().line
            && next.col > headEnd
            && operand.line == next.line
            && operand.col == nextEnd
            && (operand.type == TokenType::DOT
                || operand.type == TokenType::DOT_SLASH
                || operand.type == TokenType::DOT_BACKSLASH
                || operand.type == TokenType::SLASH
                || operand.type == TokenType::BACKSLASH
                || operand.type == TokenType::IDENTIFIER);
    }

    // Если следующий токен — оператор, скобка, присваивание, терминатор
    // или конец файла — это НЕ command-style.
    switch (next.type) {
    // Присваивание и скобочный доступ
    case TokenType::ASSIGN:
    case TokenType::LPAREN:
    case TokenType::LBRACE:
    // Доступ к полю / транспонирование
    case TokenType::DOT:
    case TokenType::APOSTROPHE:
    case TokenType::DOT_APOSTROPHE:
    // Арифметические и логические операторы
    case TokenType::PLUS:
    case TokenType::STAR:
    case TokenType::BACKSLASH:
    case TokenType::CARET:
    case TokenType::DOT_STAR:
    case TokenType::DOT_SLASH:
    case TokenType::DOT_BACKSLASH:
    case TokenType::DOT_CARET:
    // Сравнения
    case TokenType::EQ:
    case TokenType::NEQ:
    case TokenType::LT:
    case TokenType::GT:
    case TokenType::LEQ:
    case TokenType::GEQ:
    // Логические
    case TokenType::AND:
    case TokenType::OR:
    case TokenType::AND_SHORT:
    case TokenType::OR_SHORT:
    // Colon (x:y — range)
    case TokenType::COLON:
    // Терминаторы
    case TokenType::SEMICOLON:
    case TokenType::NEWLINE:
    case TokenType::COMMA:
    case TokenType::RPAREN:
    case TokenType::RBRACKET:
    case TokenType::RBRACE:
    case TokenType::END_OF_INPUT:
        return false;
    default:
        break;
    }

    // Аргумент должен быть на той же строке
    if (next.line != current().line)
        return false;

    // Допустимые типы первого аргумента
    switch (next.type) {
    case TokenType::IDENTIFIER:
    case TokenType::STRING:
    case TokenType::DQSTRING:
    case TokenType::NUMBER:
    case TokenType::KW_TRUE:
    case TokenType::KW_FALSE:
    case TokenType::KW_GLOBAL:
        return true;
    case TokenType::KW_IF:
        return current().value == "dbstop" || current().value == "dbclear";
    default:
        return false;
    }
}

ASTNodePtr Parser::parseCommandStyleCall()
{
    auto [ln, cl] = loc();

    // Имя функции
    keel::String funcName = current().value.clone();
    advance();

    auto node = makeNode(NodeType::COMMAND_CALL, ln, cl);
    node->strValue = keel::move(funcName);

    // Собираем аргументы до конца statement (NEWLINE, SEMICOLON, EOF).
    // Reference semantics: everything after the command head up to the
    // statement terminator is split on WHITESPACE into char-literal
    // arguments — no operator interpretation of ':' '/' '.' '-' inside.
    // Tokens don't carry whitespace, but they carry (line, col, value),
    // so a gap between the previous token's end column and the next
    // token's start column reconstructs the space that splits arguments.
    keel::i32 cmdLine = ln;
    bool haveArg = false;
    keel::String argStr;
    keel::i32 argLine = 0, argCol = 0;
    keel::i32 prevEnd = -1; // col just past the source text of the previous token

    auto tokenEndCol = [](const Token &t) {
        if (t.endCol > 0)
            return t.endCol - 1;
        // Quoted strings store the UNQUOTED value but span the quotes in
        // the source (opening quote at t.col, closing after the value).
        if (t.type == TokenType::STRING || t.type == TokenType::DQSTRING)
            return t.col + keel::as<keel::i32>(t.value.size()) + 1;
        return t.col + keel::as<keel::i32>(t.value.size()) - 1;
    };
    auto flushArg = [&]() {
        if (!haveArg)
            return;
        auto arg = makeNode(NodeType::STRING_LITERAL, argLine, argCol);
        arg->strValue = keel::move(argStr);
        node->children.push_back(keel::move(arg));
        haveArg = false;
        argStr.clear();
    };

    while (!isAtEnd() && !check(TokenType::NEWLINE) && !check(TokenType::SEMICOLON)
           && !check(TokenType::COMMA) && current().line == cmdLine) {
        const Token &tok = current();
        // A whitespace gap before this token starts a new argument.
        if (haveArg && tok.col > prevEnd)
            flushArg();
        if (!haveArg) {
            argLine = tok.line;
            argCol = tok.col;
            haveArg = true;
        }
        argStr.append(tok.value);
        prevEnd = tokenEndCol(tok) + 1;
        advance();
    }
    flushArg();

    node->suppressOutput = consumeStmtTerminator(*node);
    skipNewlines();
    return node;
}

ASTNodePtr Parser::parseExpressionStatement()
{
    // Command-style вызов: clear all, grid on, cd dir, и т.д.
    // Проверяем ДО multi-assign и expression parsing.
    if (isCommandStyleCall())
        return parseCommandStyleCall();

    // Попытка multi-assign: [a, b] = expr  или  [~, b] = expr
    if (check(TokenType::LBRACKET)) {
        keel::usize save = pos_;
        auto ma = tryMultiAssign();
        if (ma)
            return ma;
        pos_ = save;
    }

    auto [startLine, startCol] = loc();
    auto expr = parseExpression();

    if (check(TokenType::ASSIGN)) {
        advance();

        // `[lvalue] = rhs` — a single-element bracketed target is just a
        // plain assignment to that one lvalue. tryMultiAssign() above only
        // accepts bare identifiers, so a non-identifier target like
        // `[r.B] = r.b`, `[a(1)] = x` or `[c{1}] = x` falls through here as
        // an ASSIGN whose LHS is a 1x1 MATRIX_LITERAL — which neither the
        // TreeWalker nor the VM compiler can assign to. Unwrap it to the
        // inner lvalue so both backends see `lvalue = rhs`. A single-target
        // `[X] = Y` is treated identically to `X = Y`.
        if (expr && expr->type == NodeType::MATRIX_LITERAL
            && expr->children.size() == 1
            && expr->children[0]
            && expr->children[0]->children.size() == 1
            && expr->children[0]->children[0]) {
            NodeType it = expr->children[0]->children[0]->type;
            if (it == NodeType::IDENTIFIER || it == NodeType::FIELD_ACCESS
                || it == NodeType::CALL || it == NodeType::CELL_INDEX
                || it == NodeType::DYNAMIC_FIELD_ACCESS) {
                expr = keel::move(expr->children[0]->children[0]);
            }
        }

        // FIX #12: Distinguish `A(idx) = []` (delete elements, only when `[]`
        // is the entire RHS expression) from `x = []`, `x = []'`, or `C{k} = []`
        // (normal expression / cell-content assignment handled by parseExpression()).
        bool isIndexedLhs = (expr->type == NodeType::CALL);
        if (isIndexedLhs && check(TokenType::LBRACKET) && peekToken(1).type == TokenType::RBRACKET) {
            TokenType afterEmpty = peekToken(2).type;
            if (afterEmpty == TokenType::SEMICOLON || afterEmpty == TokenType::COMMA
                || afterEmpty == TokenType::NEWLINE || afterEmpty == TokenType::END_OF_INPUT
                || afterEmpty == TokenType::KW_END || afterEmpty == TokenType::KW_ELSE
                || afterEmpty == TokenType::KW_ELSEIF || afterEmpty == TokenType::KW_CATCH
                || afterEmpty == TokenType::KW_CASE || afterEmpty == TokenType::KW_OTHERWISE) {
                advance();  // [
                advance();  // ]
                auto node = makeNode(NodeType::DELETE_ASSIGN, startLine, startCol);
                node->children.push_back(keel::move(expr));
                node->suppressOutput = consumeStmtTerminator(*node);
                skipNewlines();
                return node;
            }
        }
        auto rhs = parseExpression();
        auto node = makeNode(NodeType::ASSIGN, startLine, startCol);
        node->children.push_back(keel::move(expr));
        node->children.push_back(keel::move(rhs));
        node->suppressOutput = consumeStmtTerminator(*node);
        skipNewlines();
        return node;
    }

    auto stmt = makeNode(NodeType::EXPR_STMT, startLine, startCol);
    stmt->children.push_back(keel::move(expr));
    stmt->suppressOutput = consumeStmtTerminator(*stmt);
    skipNewlines();
    return stmt;
}

ASTNodePtr Parser::tryMultiAssign()
{
    // Мягкий разбор — возвращает nullptr без исключений при неудаче.
    // Поддерживает ~ (tilde) для игнорируемых выходов: [~, b] = func()
    if (!check(TokenType::LBRACKET))
        return nullptr;

    auto [startLine, startCol] = loc();
    advance();

    keel::Array<keel::String> names;
    keel::Array<ASTNodePtr> targets;
    bool anyComplex = false;

    // Разбор одного выходного элемента: ~ , bare identifier, или
    // сложный lvalue (s.f / a(i) / c{i} / s.(e) / s.a.b ...).
    // Возвращает false при не-lvalue — caller откатывает pos_ и
    // трактует `[...]` как обычный matrix literal.
    auto parseElem = [&]() -> bool {
        if (check(TokenType::TILDE)) {
            advance();
            names.push_back(keel::String::from("~"));
            targets.push_back(nullptr);
            return true;
        }
        if (!check(TokenType::IDENTIFIER))
            return false;
        auto expr = parsePostfix();
        if (!expr)
            return false;
        switch (expr->type) {
        case NodeType::IDENTIFIER:
            names.push_back(expr->strValue.clone());
            break;
        case NodeType::FIELD_ACCESS:
        case NodeType::DYNAMIC_FIELD_ACCESS:
        case NodeType::CALL:
        case NodeType::INDEX:
        case NodeType::CELL_INDEX:
            anyComplex = true;
            names.emplace_back(); // empty — authoritative target is in lhsTargets
            break;
        default:
            return false; // not an assignable lvalue (e.g. a transpose / binop)
        }
        targets.push_back(keel::move(expr));
        return true;
    };

    // Первый элемент
    if (!parseElem())
        return nullptr;

    // Остальные элементы через запятую или пробел ([a, b] = ... и [a b] = ...)
    while (!check(TokenType::RBRACKET) && !isAtEnd()) {
        match(TokenType::COMMA);
        if (check(TokenType::RBRACKET))
            break;
        if (!parseElem())
            return nullptr;
    }

    if (!check(TokenType::RBRACKET))
        return nullptr;
    advance();

    if (!check(TokenType::ASSIGN))
        return nullptr;

    // Точка невозврата: после '=' это точно multi-assign.
    // Ошибка в RHS — реальная синтаксическая ошибка.
    advance();

    auto rhs = parseExpression();
    if (names.size() > 1 && rhs && rhs->type == NodeType::IDENTIFIER) {
        auto callNode = makeNode(NodeType::CALL, rhs->line, rhs->col);
        callNode->children.push_back(keel::move(rhs));
        rhs = keel::move(callNode);
    }
    auto node = makeNode(NodeType::MULTI_ASSIGN, startLine, startCol);
    node->returnNames = keel::move(names);
    // Прикрепляем полноценные lvalue-цели только когда есть хотя бы одна
    // сложная — простой путь (все идентификаторы / ~) остаётся на
    // returnNames без изменений (нулевой риск регрессии).
    if (anyComplex)
        node->lhsTargets = keel::move(targets);
    node->children.push_back(keel::move(rhs));
    node->suppressOutput = consumeStmtTerminator(*node);
    skipNewlines();
    return node;
}

// ============================================================
// Block
// ============================================================

ASTNodePtr Parser::parseBlock(std::initializer_list<TokenType> terminators)
{
    NestingGuard guard(*this);
    auto [ln, cl] = loc();
    auto block = makeNode(NodeType::BLOCK, ln, cl);
    while (!isAtEnd()) {
        if (isTerminator(terminators))
            return block;
        keel::usize before = pos_;
        auto stmt = parseStatement();
        if (stmt)
            block->children.push_back(keel::move(stmt));
        skipNewlines();
        if (pos_ == before) {
            keel::String err = keel::format("Parse error: stuck in block at line {} col {}",
                                            current().line, current().col);
            throw numkit::Error(err.c_str());
        }
    }
    return block;
}

} // namespace numkit
