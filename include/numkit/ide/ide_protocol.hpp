#pragma once

// Pure engine-free binary wire protocol shared between numkit (server) and
// numkit/ide (client). Intentionally includes only <keel/...> headers so UI
// targets never depend on libnumkit or numkit/value.

#include <keel/array.h>
#include <keel/complex.h>
#include <keel/core.h>
#include <keel/error.h>
#include <keel/ipc.h>
#include <keel/optional.h>
#include <keel/result.h>
#include <keel/small_array.h>
#include <keel/string.h>

namespace numkit::ide {

inline constexpr keel::u32 kIdeMagic = 0x50494B4Eu; // 'NKIP' in little-endian
inline constexpr keel::u32 kDefaultTileSize = 64u;

enum class IdeMsgType : keel::u16 {
    // Requests (Client -> Engine)
    PingReq = 1u,
    EvalReq = 2u,
    CancelReq = 3u,
    ResetWorkspaceReq = 4u,
    GetWorkspaceReq = 5u,
    GetVarShapeReq = 6u,
    GetVarStatsReq = 7u,
    GetVarTileReq = 8u,
    InspectPathReq = 9u,
    MutateVarReq = 10u,
    GetCwdReq = 11u,
    SetCwdReq = 12u,
    CompleteReq = 13u,
    ShutdownReq = 14u,
    CheckSyntaxReq = 15u,
    DebugStartReq = 16u,
    DebugStepReq = 17u,
    DebugSelectFrameReq = 18u,
    OpenClientEndpointReq = 19u,
    GetFigureListReq = 20u,
    QueryFigureViewReq = 21u,
    FigureHitTestReq = 22u,
    FigureInteractReq = 23u,
    FigureExportReq = 24u,

    // Responses & Push Events (Engine -> Client)
    PongResp = 101u,
    StdoutChunkEvt = 102u,
    EvalResp = 104u,
    WorkspaceSnapResp = 105u,
    VarShapeResp = 106u,
    VarStatsResp = 107u,
    VarTileResp = 108u,
    InspectPathResp = 109u,
    MutateVarResp = 110u,
    CwdResp = 111u,
    CompleteResp = 112u,
    CheckSyntaxResp = 113u,
    DebugStateResp = 114u,
    ClientEndpointResp = 115u,
    FigureListResp = 116u,
    FigureViewResp = 117u,
    FigureHitTestResp = 118u,
    FigureInteractResp = 119u,
    FigureExportResp = 120u,
    ErrorResp = 199u,
};

enum class WireDType : keel::u8 {
    Empty = 0u,
    Float64 = 1u,
    Float32 = 2u,
    Complex64 = 3u,
    Logical = 4u,
    Char = 5u,
    Int8 = 6u,
    Int16 = 7u,
    Int32 = 8u,
    Int64 = 9u,
    UInt8 = 10u,
    UInt16 = 11u,
    UInt32 = 12u,
    UInt64 = 13u,
    String = 14u,
    Cell = 15u,
    Struct = 16u,
    FuncHandle = 17u,
    Object = 18u,
};

[[nodiscard]] constexpr keel::usize wire_dtype_elem_bytes(WireDType dt) noexcept {
    switch (dt) {
    case WireDType::Float64:
    case WireDType::Int64:
    case WireDType::UInt64:
        return 8u;
    case WireDType::Complex64:
        return 16u;
    case WireDType::Float32:
    case WireDType::Int32:
    case WireDType::UInt32:
        return 4u;
    case WireDType::Int16:
    case WireDType::UInt16:
        return 2u;
    case WireDType::Logical:
    case WireDType::Char:
    case WireDType::Int8:
    case WireDType::UInt8:
        return 1u;
    default:
        return 0u;
    }
}

enum class VarKind : keel::u8 {
    Scalar = 0u,
    Vector = 1u,
    Matrix = 2u,
    NDArray = 3u,
    String = 4u,
    Struct = 5u,
    Cell = 6u,
    Object = 7u,
    FuncHandle = 8u,
};

enum class StepKind : keel::u8 {
    Field = 0u,
    StructElem = 1u,
    CellElem = 2u,
};

enum class InspectNodeKind : keel::u8 {
    MatrixOrScalar = 0u,
    StructScalar = 1u,
    StructArray = 2u,
    CellArray = 3u,
};

enum class MutateKind : keel::u8 {
    SetCellExpr = 0u,
    StructAddField = 1u,
    StructRenameField = 2u,
    StructDeleteField = 3u,
    StructDuplicateField = 4u,
    DeleteVar = 5u,
    RenameVar = 6u,
    DuplicateVar = 7u,
};

// ============================================================================
// Wire Data Structures
// ============================================================================

struct InspectStep {
    StepKind kind = StepKind::Field;
    keel::u64 index = 0u;
    keel::String field_name{};

    [[nodiscard]] InspectStep clone(keel::Allocator* alloc = nullptr) const {
        return InspectStep{kind, index, field_name.clone(alloc)};
    }
};

struct VarStatsData {
    bool has_basic = false;
    bool has_order = false;
    bool has_nan = false;
    keel::u64 finite_count = 0u;
    keel::f64 min_val = 0.0;
    keel::f64 max_val = 0.0;
    keel::f64 mean_val = 0.0;
    keel::f64 median_val = 0.0;
    keel::f64 mode_val = 0.0;
    keel::f64 var_val = 0.0;
    keel::f64 std_val = 0.0;
};

struct WorkspaceVarEntry {
    keel::String name{};
    keel::String class_name{};
    keel::String preview{};
    WireDType dtype = WireDType::Empty;
    VarKind kind = VarKind::Matrix;
    bool can_drill = true;
    keel::u64 numel = 0u;
    keel::u64 bytes = 0u;
    keel::SmallArray<keel::u64, 4> dims{};
    VarStatsData stats{};

    [[nodiscard]] WorkspaceVarEntry clone(keel::Allocator* alloc = nullptr) const {
        WorkspaceVarEntry out;
        out.name = name.clone(alloc);
        out.class_name = class_name.clone(alloc);
        out.preview = preview.clone(alloc);
        out.dtype = dtype;
        out.kind = kind;
        out.can_drill = can_drill;
        out.numel = numel;
        out.bytes = bytes;
        out.dims = dims.clone(alloc);
        out.stats = stats;
        return out;
    }
};

struct WorkspaceSnapResponse {
    keel::Array<WorkspaceVarEntry> variables{};
};

struct EvalRequest {
    keel::String code{};
    keel::String script_dir{};
    keel::String script_file{};
    bool silent = false;
    bool emit_workspace_snap = true;
};

struct WireStackFrame {
    keel::String file{};
    keel::String function_name{};
    keel::u32 line = 0u;
    keel::u32 col = 0u;

    [[nodiscard]] WireStackFrame clone(keel::Allocator* alloc = nullptr) const {
        WireStackFrame out;
        out.file = file.clone(alloc);
        out.function_name = function_name.clone(alloc);
        out.line = line;
        out.col = col;
        return out;
    }
};

struct EvalResponse {
    bool ok = true;
    bool cancelled = false;
    keel::i32 error_line = 0;
    keel::i32 error_col = 0;
    keel::String error_id{};
    keel::String error_msg{};
    keel::String error_file{};
    keel::String error_context{};
    keel::Array<WireStackFrame> error_stack{};
};

struct StdoutChunkEvent {
    keel::u32 eval_request_id = 0u;
    bool clear_screen = false;
    keel::String text{};
};

struct VarShapeRequest {
    keel::String root_name{};
    keel::Array<InspectStep> path{};
};

struct VarShapeResponse {
    WorkspaceVarEntry meta{};
};

struct VarStatsRequest {
    keel::String root_name{};
    keel::Array<InspectStep> path{};
    keel::i64 page = -1; // -1 = whole array, >= 0 = 2D slice page
};

struct VarStatsResponse {
    VarStatsData stats{};
};

struct VarTileRequest {
    keel::String root_name{};
    keel::Array<InspectStep> path{};
    keel::u64 page = 0u;
    keel::u64 row0 = 0u;
    keel::u64 col0 = 0u;
    keel::u32 rows = kDefaultTileSize;
    keel::u32 cols = kDefaultTileSize;
};

struct VarTileResponse {
    keel::String class_name{};
    WireDType dtype = WireDType::Empty;
    keel::SmallArray<keel::u64, 4> dims{};
    keel::u64 total_rows = 0u;
    keel::u64 total_cols = 0u;
    keel::u64 total_pages = 1u;
    keel::u64 page = 0u;
    keel::u64 row0 = 0u;
    keel::u64 col0 = 0u;
    keel::u32 tile_rows = 0u;
    keel::u32 tile_cols = 0u;
    keel::Array<keel::u8> raw_bytes{};       // column-major binary elements when elem_bytes > 0
    keel::Array<keel::String> string_cells{}; // column-major text cells when elem_bytes == 0
};

struct InspectPathRequest {
    keel::String root_name{};
    keel::Array<InspectStep> path{};
    keel::u64 page = 0u;
};

struct InspectPathResponse {
    InspectNodeKind node_kind = InspectNodeKind::MatrixOrScalar;
    WorkspaceVarEntry self_meta{};
    keel::u64 page = 0u;
    keel::u64 total_pages = 1u;
    bool truncated = false;
    keel::Array<keel::String> fields{};
    keel::Array<WorkspaceVarEntry> children{};
};

struct MutateVarRequest {
    MutateKind kind = MutateKind::SetCellExpr;
    keel::String root_name{};
    keel::Array<InspectStep> path{};
    keel::u64 page = 0u;
    keel::u64 row = 0u;
    keel::u64 col = 0u;
    keel::String target_name{};
    keel::String new_name{};
};

struct MutateVarResponse {
    bool ok = true;
    keel::String error_msg{};
};

struct SetCwdRequest {
    keel::String path{};
};

struct CwdResponse {
    bool ok = true;
    keel::String path{};
    keel::String error_msg{};
};

struct CompleteRequest {
    keel::String prefix{};
};

struct CompleteResponse {
    keel::Array<keel::String> matches{};
};

struct ErrorResponse {
    keel::i32 code = 0;
    keel::String message{};
};

enum class WireDiagSeverity : keel::u8 {
    Info = 0u,
    Warning = 1u,
    Error = 2u,
};

struct WireDiagnostic {
    keel::u32 line = 1u;
    keel::u32 col = 0u;
    keel::u32 end_col = 0u;
    WireDiagSeverity severity = WireDiagSeverity::Error;
    keel::String code{};
    keel::String message{};
};

struct CheckSyntaxRequest {
    keel::String code{};
};

struct CheckSyntaxResponse {
    keel::Array<WireDiagnostic> diagnostics{};
};

enum class WireDebugAction : keel::u8 {
    Continue = 0u,
    StepOver = 1u,
    StepInto = 2u,
    StepOut = 3u,
    Stop = 4u,
};

struct WireWatchEntry {
    keel::String expr{};
    keel::String value{};
};

struct DebugStartRequest {
    keel::String code{};
    keel::String script_dir{};
    keel::String script_file{};
    keel::Array<keel::u16> breakpoints{};
    keel::Array<keel::String> watches{};
    bool stop_on_error = false;
    bool step_first_line = false;
};

struct DebugStepRequest {
    WireDebugAction action = WireDebugAction::Continue;
    keel::Array<keel::u16> breakpoints{};
    keel::Array<keel::String> watches{};
    bool stop_on_error = false;
};

struct DebugSelectFrameRequest {
    keel::u32 depth = 0u;
};

struct DebugStateResponse {
    bool paused = false;
    bool at_error_pause = false;
    keel::u32 line = 0u;
    keel::u32 col = 0u;
    keel::u32 selected_depth = 0u;
    keel::String function_name{};
    keel::String script_file{};
    keel::Array<WireStackFrame> frames{};
    keel::Array<WireWatchEntry> watches{};
    keel::i32 error_line = 0;
    keel::i32 error_col = 0;
    keel::String error_id{};
    keel::String error_msg{};
};

struct ClientEndpointResponse {
    bool ok = true;
    keel::String endpoint{};
    keel::String error_msg{};
};

// ============================================================================
// Binary Wire Codecs
// ============================================================================

namespace detail {

inline void write_path(keel::ipc::WireWriter& w, keel::ArrayRef<InspectStep> path) {
    w.write_u32(keel::as<keel::u32>(path.size()));
    for (keel::usize i = 0; i < path.size(); ++i) {
        w.write_u8(keel::to_underlying(path[i].kind));
        w.write_u64(path[i].index);
        w.write_str(path[i].field_name.as_ref());
    }
}

[[nodiscard]] inline keel::Result<keel::Array<InspectStep>> read_path(
    keel::ipc::WireReader& r,
    keel::Allocator* alloc = nullptr
) {
    KEEL_TRY_ASSIGN(const keel::u32 count, r.read_u32());
    if (count > 1024u) {
        return keel::Error{keel::ErrorCode::InvalidData, 0};
    }
    keel::Array<InspectStep> out(alloc);
    out.reserve(count);
    for (keel::u32 i = 0; i < count; ++i) {
        KEEL_TRY_ASSIGN(const keel::u8 kind_raw, r.read_u8());
        if (kind_raw > keel::to_underlying(StepKind::CellElem)) {
            return keel::Error{keel::ErrorCode::InvalidData, 0};
        }
        KEEL_TRY_ASSIGN(const keel::u64 idx, r.read_u64());
        KEEL_TRY_ASSIGN(const keel::StringRef fname, r.read_str());
        InspectStep st;
        st.kind = static_cast<StepKind>(kind_raw);
        st.index = idx;
        st.field_name = keel::String::from(fname, alloc);
        out.push_back(keel::move(st));
    }
    return out;
}

inline void write_stats(keel::ipc::WireWriter& w, const VarStatsData& s) {
    w.write_bool(s.has_basic);
    w.write_bool(s.has_order);
    w.write_bool(s.has_nan);
    w.write_u64(s.finite_count);
    if (s.has_basic) {
        w.write_f64(s.min_val);
        w.write_f64(s.max_val);
        w.write_f64(s.mean_val);
        w.write_f64(s.var_val);
        w.write_f64(s.std_val);
    }
    if (s.has_order) {
        w.write_f64(s.median_val);
        w.write_f64(s.mode_val);
    }
}

[[nodiscard]] inline keel::Result<VarStatsData> read_stats(keel::ipc::WireReader& r) {
    VarStatsData s{};
    KEEL_TRY_ASSIGN(s.has_basic, r.read_bool());
    KEEL_TRY_ASSIGN(s.has_order, r.read_bool());
    KEEL_TRY_ASSIGN(s.has_nan, r.read_bool());
    KEEL_TRY_ASSIGN(s.finite_count, r.read_u64());
    if (s.has_basic) {
        KEEL_TRY_ASSIGN(s.min_val, r.read_f64());
        KEEL_TRY_ASSIGN(s.max_val, r.read_f64());
        KEEL_TRY_ASSIGN(s.mean_val, r.read_f64());
        KEEL_TRY_ASSIGN(s.var_val, r.read_f64());
        KEEL_TRY_ASSIGN(s.std_val, r.read_f64());
    }
    if (s.has_order) {
        KEEL_TRY_ASSIGN(s.median_val, r.read_f64());
        KEEL_TRY_ASSIGN(s.mode_val, r.read_f64());
    }
    return s;
}

inline void write_dims(keel::ipc::WireWriter& w, const keel::SmallArray<keel::u64, 4>& dims) {
    w.write_u8(keel::as<keel::u8>(dims.size()));
    for (keel::usize i = 0; i < dims.size(); ++i) {
        w.write_u64(dims[i]);
    }
}

[[nodiscard]] inline keel::Result<keel::SmallArray<keel::u64, 4>> read_dims(
    keel::ipc::WireReader& r,
    keel::Allocator* alloc = nullptr
) {
    KEEL_TRY_ASSIGN(const keel::u8 nd, r.read_u8());
    if (nd > 64u) {
        return keel::Error{keel::ErrorCode::InvalidData, 0};
    }
    keel::SmallArray<keel::u64, 4> dims(alloc);
    for (keel::u8 i = 0; i < nd; ++i) {
        KEEL_TRY_ASSIGN(const keel::u64 d, r.read_u64());
        dims.push_back(d);
    }
    return dims;
}

inline void write_var_entry(keel::ipc::WireWriter& w, const WorkspaceVarEntry& e) {
    w.write_str(e.name.as_ref());
    w.write_str(e.class_name.as_ref());
    w.write_str(e.preview.as_ref());
    w.write_u8(keel::to_underlying(e.dtype));
    w.write_u8(keel::to_underlying(e.kind));
    w.write_bool(e.can_drill);
    w.write_u64(e.numel);
    w.write_u64(e.bytes);
    write_dims(w, e.dims);
    write_stats(w, e.stats);
}

[[nodiscard]] inline keel::Result<WorkspaceVarEntry> read_var_entry(
    keel::ipc::WireReader& r,
    keel::Allocator* alloc = nullptr
) {
    WorkspaceVarEntry e;
    KEEL_TRY_ASSIGN(const keel::StringRef name, r.read_str());
    KEEL_TRY_ASSIGN(const keel::StringRef cls, r.read_str());
    KEEL_TRY_ASSIGN(const keel::StringRef prev, r.read_str());
    KEEL_TRY_ASSIGN(const keel::u8 dt_raw, r.read_u8());
    KEEL_TRY_ASSIGN(const keel::u8 kind_raw, r.read_u8());
    if (dt_raw > keel::to_underlying(WireDType::Object) ||
        kind_raw > keel::to_underlying(VarKind::FuncHandle)) {
        return keel::Error{keel::ErrorCode::InvalidData, 0};
    }
    KEEL_TRY_ASSIGN(e.can_drill, r.read_bool());
    KEEL_TRY_ASSIGN(e.numel, r.read_u64());
    KEEL_TRY_ASSIGN(e.bytes, r.read_u64());
    KEEL_TRY_ASSIGN(e.dims, read_dims(r, alloc));
    KEEL_TRY_ASSIGN(e.stats, read_stats(r));

    e.name = keel::String::from(name, alloc);
    e.class_name = keel::String::from(cls, alloc);
    e.preview = keel::String::from(prev, alloc);
    e.dtype = static_cast<WireDType>(dt_raw);
    e.kind = static_cast<VarKind>(kind_raw);
    return e;
}

} // namespace detail

// ── EvalReq / EvalResp / StdoutChunkEvt ───────────────────────────────────────

[[nodiscard]] inline keel::Result<keel::ipc::Frame> encode_eval_req(
    keel::u32 req_id,
    const EvalRequest& req,
    keel::Allocator* alloc = nullptr
) {
    keel::ipc::WireWriter w(alloc);
    w.write_str(req.code.as_ref());
    w.write_str(req.script_dir.as_ref());
    w.write_str(req.script_file.as_ref());
    w.write_bool(req.silent);
    w.write_bool(req.emit_workspace_snap);
    return w.finish_frame(keel::to_underlying(IdeMsgType::EvalReq), req_id);
}

[[nodiscard]] inline keel::Result<EvalRequest> decode_eval_req(
    keel::ByteRef payload,
    keel::Allocator* alloc = nullptr
) {
    keel::ipc::WireReader r(payload);
    KEEL_TRY_ASSIGN(const keel::StringRef code, r.read_str());
    KEEL_TRY_ASSIGN(const keel::StringRef sdir, r.read_str());
    KEEL_TRY_ASSIGN(const keel::StringRef sfile, r.read_str());
    KEEL_TRY_ASSIGN(const bool silent, r.read_bool());
    KEEL_TRY_ASSIGN(const bool emit_snap, r.read_bool());
    EvalRequest out;
    out.code = keel::String::from(code, alloc);
    out.script_dir = keel::String::from(sdir, alloc);
    out.script_file = keel::String::from(sfile, alloc);
    out.silent = silent;
    out.emit_workspace_snap = emit_snap;
    return out;
}

[[nodiscard]] inline keel::Result<keel::ipc::Frame> encode_eval_resp(
    keel::u32 req_id,
    const EvalResponse& resp,
    keel::Allocator* alloc = nullptr
) {
    keel::ipc::WireWriter w(alloc);
    w.write_bool(resp.ok);
    w.write_bool(resp.cancelled);
    w.write_i32(resp.error_line);
    w.write_i32(resp.error_col);
    w.write_str(resp.error_id.as_ref());
    w.write_str(resp.error_msg.as_ref());
    w.write_str(resp.error_file.as_ref());
    w.write_str(resp.error_context.as_ref());
    w.write_u32(keel::as<keel::u32>(resp.error_stack.size()));
    for (keel::usize i = 0u; i < resp.error_stack.size(); ++i) {
        w.write_str(resp.error_stack[i].file.as_ref());
        w.write_str(resp.error_stack[i].function_name.as_ref());
        w.write_u32(resp.error_stack[i].line);
        w.write_u32(resp.error_stack[i].col);
    }
    return w.finish_frame(keel::to_underlying(IdeMsgType::EvalResp), req_id);
}

[[nodiscard]] inline keel::Result<EvalResponse> decode_eval_resp(
    keel::ByteRef payload,
    keel::Allocator* alloc = nullptr
) {
    keel::ipc::WireReader r(payload);
    EvalResponse out;
    KEEL_TRY_ASSIGN(out.ok, r.read_bool());
    KEEL_TRY_ASSIGN(out.cancelled, r.read_bool());
    KEEL_TRY_ASSIGN(out.error_line, r.read_i32());
    KEEL_TRY_ASSIGN(out.error_col, r.read_i32());
    KEEL_TRY_ASSIGN(const keel::StringRef eid, r.read_str());
    KEEL_TRY_ASSIGN(const keel::StringRef emsg, r.read_str());
    KEEL_TRY_ASSIGN(const keel::StringRef efile, r.read_str());
    KEEL_TRY_ASSIGN(const keel::StringRef ectx, r.read_str());
    KEEL_TRY_ASSIGN(const keel::u32 nstack, r.read_u32());
    if (nstack > 4096u) {
        return keel::Error{keel::ErrorCode::InvalidData, 0};
    }
    out.error_id = keel::String::from(eid, alloc);
    out.error_msg = keel::String::from(emsg, alloc);
    out.error_file = keel::String::from(efile, alloc);
    out.error_context = keel::String::from(ectx, alloc);
    out.error_stack = keel::Array<WireStackFrame>(alloc);
    out.error_stack.reserve(nstack);
    for (keel::u32 i = 0u; i < nstack; ++i) {
        WireStackFrame f;
        KEEL_TRY_ASSIGN(const keel::StringRef ffile, r.read_str());
        KEEL_TRY_ASSIGN(const keel::StringRef fname, r.read_str());
        KEEL_TRY_ASSIGN(f.line, r.read_u32());
        KEEL_TRY_ASSIGN(f.col, r.read_u32());
        f.file = keel::String::from(ffile, alloc);
        f.function_name = keel::String::from(fname, alloc);
        out.error_stack.push_back(keel::move(f));
    }
    return out;
}

[[nodiscard]] inline keel::Result<keel::ipc::Frame> encode_stdout_chunk(
    const StdoutChunkEvent& evt,
    keel::Allocator* alloc = nullptr
) {
    keel::ipc::WireWriter w(alloc);
    w.write_u32(evt.eval_request_id);
    w.write_bool(evt.clear_screen);
    w.write_str(evt.text.as_ref());
    return w.finish_frame(keel::to_underlying(IdeMsgType::StdoutChunkEvt), 0u);
}

[[nodiscard]] inline keel::Result<StdoutChunkEvent> decode_stdout_chunk(
    keel::ByteRef payload,
    keel::Allocator* alloc = nullptr
) {
    keel::ipc::WireReader r(payload);
    StdoutChunkEvent out;
    KEEL_TRY_ASSIGN(out.eval_request_id, r.read_u32());
    KEEL_TRY_ASSIGN(out.clear_screen, r.read_bool());
    KEEL_TRY_ASSIGN(const keel::StringRef text, r.read_str());
    out.text = keel::String::from(text, alloc);
    return out;
}

// ── WorkspaceSnapResp ────────────────────────────────────────────────────────

[[nodiscard]] inline keel::Result<keel::ipc::Frame> encode_workspace_snap(
    keel::u32 req_id,
    const WorkspaceSnapResponse& snap,
    keel::Allocator* alloc = nullptr
) {
    keel::ipc::WireWriter w(alloc);
    w.write_u32(keel::as<keel::u32>(snap.variables.size()));
    for (keel::usize i = 0; i < snap.variables.size(); ++i) {
        detail::write_var_entry(w, snap.variables[i]);
    }
    return w.finish_frame(keel::to_underlying(IdeMsgType::WorkspaceSnapResp), req_id);
}

[[nodiscard]] inline keel::Result<WorkspaceSnapResponse> decode_workspace_snap(
    keel::ByteRef payload,
    keel::Allocator* alloc = nullptr
) {
    keel::ipc::WireReader r(payload);
    KEEL_TRY_ASSIGN(const keel::u32 n, r.read_u32());
    WorkspaceSnapResponse snap;
    snap.variables = keel::Array<WorkspaceVarEntry>(alloc);
    snap.variables.reserve(n);
    for (keel::u32 i = 0; i < n; ++i) {
        KEEL_TRY_ASSIGN(WorkspaceVarEntry e, detail::read_var_entry(r, alloc));
        snap.variables.push_back(keel::move(e));
    }
    return snap;
}

// ── VarShapeReq / VarShapeResp ───────────────────────────────────────────────

[[nodiscard]] inline keel::Result<keel::ipc::Frame> encode_var_shape_req(
    keel::u32 req_id,
    const VarShapeRequest& req,
    keel::Allocator* alloc = nullptr
) {
    keel::ipc::WireWriter w(alloc);
    w.write_str(req.root_name.as_ref());
    detail::write_path(w, req.path.as_ref());
    return w.finish_frame(keel::to_underlying(IdeMsgType::GetVarShapeReq), req_id);
}

[[nodiscard]] inline keel::Result<VarShapeRequest> decode_var_shape_req(
    keel::ByteRef payload,
    keel::Allocator* alloc = nullptr
) {
    keel::ipc::WireReader r(payload);
    KEEL_TRY_ASSIGN(const keel::StringRef root, r.read_str());
    KEEL_TRY_ASSIGN(keel::Array<InspectStep> path, detail::read_path(r, alloc));
    return VarShapeRequest{keel::String::from(root, alloc), keel::move(path)};
}

[[nodiscard]] inline keel::Result<keel::ipc::Frame> encode_var_shape_resp(
    keel::u32 req_id,
    const VarShapeResponse& resp,
    keel::Allocator* alloc = nullptr
) {
    keel::ipc::WireWriter w(alloc);
    detail::write_var_entry(w, resp.meta);
    return w.finish_frame(keel::to_underlying(IdeMsgType::VarShapeResp), req_id);
}

[[nodiscard]] inline keel::Result<VarShapeResponse> decode_var_shape_resp(
    keel::ByteRef payload,
    keel::Allocator* alloc = nullptr
) {
    keel::ipc::WireReader r(payload);
    KEEL_TRY_ASSIGN(WorkspaceVarEntry meta, detail::read_var_entry(r, alloc));
    return VarShapeResponse{keel::move(meta)};
}

// ── VarStatsReq / VarStatsResp ───────────────────────────────────────────────

[[nodiscard]] inline keel::Result<keel::ipc::Frame> encode_var_stats_req(
    keel::u32 req_id,
    const VarStatsRequest& req,
    keel::Allocator* alloc = nullptr
) {
    keel::ipc::WireWriter w(alloc);
    w.write_str(req.root_name.as_ref());
    detail::write_path(w, req.path.as_ref());
    w.write_i64(req.page);
    return w.finish_frame(keel::to_underlying(IdeMsgType::GetVarStatsReq), req_id);
}

[[nodiscard]] inline keel::Result<VarStatsRequest> decode_var_stats_req(
    keel::ByteRef payload,
    keel::Allocator* alloc = nullptr
) {
    keel::ipc::WireReader r(payload);
    KEEL_TRY_ASSIGN(const keel::StringRef root, r.read_str());
    KEEL_TRY_ASSIGN(keel::Array<InspectStep> path, detail::read_path(r, alloc));
    KEEL_TRY_ASSIGN(const keel::i64 page, r.read_i64());
    return VarStatsRequest{keel::String::from(root, alloc), keel::move(path), page};
}

[[nodiscard]] inline keel::Result<keel::ipc::Frame> encode_var_stats_resp(
    keel::u32 req_id,
    const VarStatsResponse& resp,
    keel::Allocator* alloc = nullptr
) {
    keel::ipc::WireWriter w(alloc);
    detail::write_stats(w, resp.stats);
    return w.finish_frame(keel::to_underlying(IdeMsgType::VarStatsResp), req_id);
}

[[nodiscard]] inline keel::Result<VarStatsResponse> decode_var_stats_resp(keel::ByteRef payload) {
    keel::ipc::WireReader r(payload);
    KEEL_TRY_ASSIGN(const VarStatsData st, detail::read_stats(r));
    return VarStatsResponse{st};
}

// ── VarTileReq / VarTileResp ─────────────────────────────────────────────────

[[nodiscard]] inline keel::Result<keel::ipc::Frame> encode_var_tile_req(
    keel::u32 req_id,
    const VarTileRequest& req,
    keel::Allocator* alloc = nullptr
) {
    keel::ipc::WireWriter w(alloc);
    w.write_str(req.root_name.as_ref());
    detail::write_path(w, req.path.as_ref());
    w.write_u64(req.page);
    w.write_u64(req.row0);
    w.write_u64(req.col0);
    w.write_u32(req.rows);
    w.write_u32(req.cols);
    return w.finish_frame(keel::to_underlying(IdeMsgType::GetVarTileReq), req_id);
}

[[nodiscard]] inline keel::Result<VarTileRequest> decode_var_tile_req(
    keel::ByteRef payload,
    keel::Allocator* alloc = nullptr
) {
    keel::ipc::WireReader r(payload);
    VarTileRequest req;
    KEEL_TRY_ASSIGN(const keel::StringRef root, r.read_str());
    KEEL_TRY_ASSIGN(req.path, detail::read_path(r, alloc));
    KEEL_TRY_ASSIGN(req.page, r.read_u64());
    KEEL_TRY_ASSIGN(req.row0, r.read_u64());
    KEEL_TRY_ASSIGN(req.col0, r.read_u64());
    KEEL_TRY_ASSIGN(req.rows, r.read_u32());
    KEEL_TRY_ASSIGN(req.cols, r.read_u32());
    req.root_name = keel::String::from(root, alloc);
    return req;
}

[[nodiscard]] inline keel::Result<keel::ipc::Frame> encode_var_tile_resp(
    keel::u32 req_id,
    const VarTileResponse& resp,
    keel::Allocator* alloc = nullptr
) {
    keel::ipc::WireWriter w(alloc);
    w.write_str(resp.class_name.as_ref());
    w.write_u8(keel::to_underlying(resp.dtype));
    detail::write_dims(w, resp.dims);
    w.write_u64(resp.total_rows);
    w.write_u64(resp.total_cols);
    w.write_u64(resp.total_pages);
    w.write_u64(resp.page);
    w.write_u64(resp.row0);
    w.write_u64(resp.col0);
    w.write_u32(resp.tile_rows);
    w.write_u32(resp.tile_cols);
    w.write_blob(resp.raw_bytes.as_ref());
    w.write_u32(keel::as<keel::u32>(resp.string_cells.size()));
    for (keel::usize i = 0; i < resp.string_cells.size(); ++i) {
        w.write_str(resp.string_cells[i].as_ref());
    }
    return w.finish_frame(keel::to_underlying(IdeMsgType::VarTileResp), req_id);
}

[[nodiscard]] inline keel::Result<VarTileResponse> decode_var_tile_resp(
    keel::ByteRef payload,
    keel::Allocator* alloc = nullptr
) {
    keel::ipc::WireReader r(payload);
    VarTileResponse resp;
    KEEL_TRY_ASSIGN(const keel::StringRef cls, r.read_str());
    KEEL_TRY_ASSIGN(const keel::u8 dt_raw, r.read_u8());
    if (dt_raw > keel::to_underlying(WireDType::Object)) {
        return keel::Error{keel::ErrorCode::InvalidData, 0};
    }
    KEEL_TRY_ASSIGN(resp.dims, detail::read_dims(r, alloc));
    KEEL_TRY_ASSIGN(resp.total_rows, r.read_u64());
    KEEL_TRY_ASSIGN(resp.total_cols, r.read_u64());
    KEEL_TRY_ASSIGN(resp.total_pages, r.read_u64());
    KEEL_TRY_ASSIGN(resp.page, r.read_u64());
    KEEL_TRY_ASSIGN(resp.row0, r.read_u64());
    KEEL_TRY_ASSIGN(resp.col0, r.read_u64());
    KEEL_TRY_ASSIGN(resp.tile_rows, r.read_u32());
    KEEL_TRY_ASSIGN(resp.tile_cols, r.read_u32());
    KEEL_TRY_ASSIGN(const keel::ByteRef raw, r.read_blob());
    KEEL_TRY_ASSIGN(const keel::u32 str_count, r.read_u32());

    resp.class_name = keel::String::from(cls, alloc);
    resp.dtype = static_cast<WireDType>(dt_raw);
    resp.raw_bytes = keel::Array<keel::u8>(alloc);
    if (!raw.empty()) {
        resp.raw_bytes.append(raw);
    }
    resp.string_cells = keel::Array<keel::String>(alloc);
    resp.string_cells.reserve(str_count);
    for (keel::u32 i = 0; i < str_count; ++i) {
        KEEL_TRY_ASSIGN(const keel::StringRef cell, r.read_str());
        resp.string_cells.push_back(keel::String::from(cell, alloc));
    }
    return resp;
}

// ── InspectPathReq / InspectPathResp ─────────────────────────────────────────

[[nodiscard]] inline keel::Result<keel::ipc::Frame> encode_inspect_path_req(
    keel::u32 req_id,
    const InspectPathRequest& req,
    keel::Allocator* alloc = nullptr
) {
    keel::ipc::WireWriter w(alloc);
    w.write_str(req.root_name.as_ref());
    detail::write_path(w, req.path.as_ref());
    w.write_u64(req.page);
    return w.finish_frame(keel::to_underlying(IdeMsgType::InspectPathReq), req_id);
}

[[nodiscard]] inline keel::Result<InspectPathRequest> decode_inspect_path_req(
    keel::ByteRef payload,
    keel::Allocator* alloc = nullptr
) {
    keel::ipc::WireReader r(payload);
    KEEL_TRY_ASSIGN(const keel::StringRef root, r.read_str());
    KEEL_TRY_ASSIGN(keel::Array<InspectStep> path, detail::read_path(r, alloc));
    KEEL_TRY_ASSIGN(const keel::u64 page, r.read_u64());
    return InspectPathRequest{keel::String::from(root, alloc), keel::move(path), page};
}

[[nodiscard]] inline keel::Result<keel::ipc::Frame> encode_inspect_path_resp(
    keel::u32 req_id,
    const InspectPathResponse& resp,
    keel::Allocator* alloc = nullptr
) {
    keel::ipc::WireWriter w(alloc);
    w.write_u8(keel::to_underlying(resp.node_kind));
    detail::write_var_entry(w, resp.self_meta);
    w.write_u64(resp.page);
    w.write_u64(resp.total_pages);
    w.write_bool(resp.truncated);
    w.write_u32(keel::as<keel::u32>(resp.fields.size()));
    for (keel::usize i = 0; i < resp.fields.size(); ++i) {
        w.write_str(resp.fields[i].as_ref());
    }
    w.write_u32(keel::as<keel::u32>(resp.children.size()));
    for (keel::usize i = 0; i < resp.children.size(); ++i) {
        detail::write_var_entry(w, resp.children[i]);
    }
    return w.finish_frame(keel::to_underlying(IdeMsgType::InspectPathResp), req_id);
}

[[nodiscard]] inline keel::Result<InspectPathResponse> decode_inspect_path_resp(
    keel::ByteRef payload,
    keel::Allocator* alloc = nullptr
) {
    keel::ipc::WireReader r(payload);
    KEEL_TRY_ASSIGN(const keel::u8 nk_raw, r.read_u8());
    if (nk_raw > keel::to_underlying(InspectNodeKind::CellArray)) {
        return keel::Error{keel::ErrorCode::InvalidData, 0};
    }
    InspectPathResponse resp;
    resp.node_kind = static_cast<InspectNodeKind>(nk_raw);
    KEEL_TRY_ASSIGN(resp.self_meta, detail::read_var_entry(r, alloc));
    KEEL_TRY_ASSIGN(resp.page, r.read_u64());
    KEEL_TRY_ASSIGN(resp.total_pages, r.read_u64());
    KEEL_TRY_ASSIGN(resp.truncated, r.read_bool());

    KEEL_TRY_ASSIGN(const keel::u32 nf, r.read_u32());
    resp.fields = keel::Array<keel::String>(alloc);
    resp.fields.reserve(nf);
    for (keel::u32 i = 0; i < nf; ++i) {
        KEEL_TRY_ASSIGN(const keel::StringRef f, r.read_str());
        resp.fields.push_back(keel::String::from(f, alloc));
    }

    KEEL_TRY_ASSIGN(const keel::u32 nc, r.read_u32());
    resp.children = keel::Array<WorkspaceVarEntry>(alloc);
    resp.children.reserve(nc);
    for (keel::u32 i = 0; i < nc; ++i) {
        KEEL_TRY_ASSIGN(WorkspaceVarEntry c, detail::read_var_entry(r, alloc));
        resp.children.push_back(keel::move(c));
    }
    return resp;
}

// ── MutateVarReq / MutateVarResp ─────────────────────────────────────────────

[[nodiscard]] inline keel::Result<keel::ipc::Frame> encode_mutate_var_req(
    keel::u32 req_id,
    const MutateVarRequest& req,
    keel::Allocator* alloc = nullptr
) {
    keel::ipc::WireWriter w(alloc);
    w.write_u8(keel::to_underlying(req.kind));
    w.write_str(req.root_name.as_ref());
    detail::write_path(w, req.path.as_ref());
    w.write_u64(req.page);
    w.write_u64(req.row);
    w.write_u64(req.col);
    w.write_str(req.target_name.as_ref());
    w.write_str(req.new_name.as_ref());
    return w.finish_frame(keel::to_underlying(IdeMsgType::MutateVarReq), req_id);
}

[[nodiscard]] inline keel::Result<MutateVarRequest> decode_mutate_var_req(
    keel::ByteRef payload,
    keel::Allocator* alloc = nullptr
) {
    keel::ipc::WireReader r(payload);
    KEEL_TRY_ASSIGN(const keel::u8 kind_raw, r.read_u8());
    if (kind_raw > keel::to_underlying(MutateKind::DuplicateVar)) {
        return keel::Error{keel::ErrorCode::InvalidData, 0};
    }
    MutateVarRequest req;
    req.kind = static_cast<MutateKind>(kind_raw);
    KEEL_TRY_ASSIGN(const keel::StringRef root, r.read_str());
    KEEL_TRY_ASSIGN(req.path, detail::read_path(r, alloc));
    KEEL_TRY_ASSIGN(req.page, r.read_u64());
    KEEL_TRY_ASSIGN(req.row, r.read_u64());
    KEEL_TRY_ASSIGN(req.col, r.read_u64());
    KEEL_TRY_ASSIGN(const keel::StringRef tgt, r.read_str());
    KEEL_TRY_ASSIGN(const keel::StringRef nn, r.read_str());
    req.root_name = keel::String::from(root, alloc);
    req.target_name = keel::String::from(tgt, alloc);
    req.new_name = keel::String::from(nn, alloc);
    return req;
}

[[nodiscard]] inline keel::Result<keel::ipc::Frame> encode_mutate_var_resp(
    keel::u32 req_id,
    const MutateVarResponse& resp,
    keel::Allocator* alloc = nullptr
) {
    keel::ipc::WireWriter w(alloc);
    w.write_bool(resp.ok);
    w.write_str(resp.error_msg.as_ref());
    return w.finish_frame(keel::to_underlying(IdeMsgType::MutateVarResp), req_id);
}

[[nodiscard]] inline keel::Result<MutateVarResponse> decode_mutate_var_resp(
    keel::ByteRef payload,
    keel::Allocator* alloc = nullptr
) {
    keel::ipc::WireReader r(payload);
    MutateVarResponse resp;
    KEEL_TRY_ASSIGN(resp.ok, r.read_bool());
    KEEL_TRY_ASSIGN(const keel::StringRef msg, r.read_str());
    resp.error_msg = keel::String::from(msg, alloc);
    return resp;
}

// ── Cwd / Complete / Error ───────────────────────────────────────────────────

[[nodiscard]] inline keel::Result<keel::ipc::Frame> encode_set_cwd_req(
    keel::u32 req_id,
    keel::StringRef path,
    keel::Allocator* alloc = nullptr
) {
    keel::ipc::WireWriter w(alloc);
    w.write_str(path);
    return w.finish_frame(keel::to_underlying(IdeMsgType::SetCwdReq), req_id);
}

[[nodiscard]] inline keel::Result<SetCwdRequest> decode_set_cwd_req(
    keel::ByteRef payload,
    keel::Allocator* alloc = nullptr
) {
    keel::ipc::WireReader r(payload);
    KEEL_TRY_ASSIGN(const keel::StringRef p, r.read_str());
    return SetCwdRequest{keel::String::from(p, alloc)};
}

[[nodiscard]] inline keel::Result<keel::ipc::Frame> encode_cwd_resp(
    keel::u32 req_id,
    const CwdResponse& resp,
    keel::Allocator* alloc = nullptr
) {
    keel::ipc::WireWriter w(alloc);
    w.write_bool(resp.ok);
    w.write_str(resp.path.as_ref());
    w.write_str(resp.error_msg.as_ref());
    return w.finish_frame(keel::to_underlying(IdeMsgType::CwdResp), req_id);
}

[[nodiscard]] inline keel::Result<CwdResponse> decode_cwd_resp(
    keel::ByteRef payload,
    keel::Allocator* alloc = nullptr
) {
    keel::ipc::WireReader r(payload);
    CwdResponse resp;
    KEEL_TRY_ASSIGN(resp.ok, r.read_bool());
    KEEL_TRY_ASSIGN(const keel::StringRef p, r.read_str());
    KEEL_TRY_ASSIGN(const keel::StringRef msg, r.read_str());
    resp.path = keel::String::from(p, alloc);
    resp.error_msg = keel::String::from(msg, alloc);
    return resp;
}

[[nodiscard]] inline keel::Result<keel::ipc::Frame> encode_complete_req(
    keel::u32 req_id,
    keel::StringRef prefix,
    keel::Allocator* alloc = nullptr
) {
    keel::ipc::WireWriter w(alloc);
    w.write_str(prefix);
    return w.finish_frame(keel::to_underlying(IdeMsgType::CompleteReq), req_id);
}

[[nodiscard]] inline keel::Result<CompleteRequest> decode_complete_req(
    keel::ByteRef payload,
    keel::Allocator* alloc = nullptr
) {
    keel::ipc::WireReader r(payload);
    KEEL_TRY_ASSIGN(const keel::StringRef p, r.read_str());
    return CompleteRequest{keel::String::from(p, alloc)};
}

[[nodiscard]] inline keel::Result<keel::ipc::Frame> encode_complete_resp(
    keel::u32 req_id,
    const CompleteResponse& resp,
    keel::Allocator* alloc = nullptr
) {
    keel::ipc::WireWriter w(alloc);
    w.write_u32(keel::as<keel::u32>(resp.matches.size()));
    for (keel::usize i = 0; i < resp.matches.size(); ++i) {
        w.write_str(resp.matches[i].as_ref());
    }
    return w.finish_frame(keel::to_underlying(IdeMsgType::CompleteResp), req_id);
}

[[nodiscard]] inline keel::Result<CompleteResponse> decode_complete_resp(
    keel::ByteRef payload,
    keel::Allocator* alloc = nullptr
) {
    keel::ipc::WireReader r(payload);
    KEEL_TRY_ASSIGN(const keel::u32 n, r.read_u32());
    CompleteResponse resp;
    resp.matches = keel::Array<keel::String>(alloc);
    resp.matches.reserve(n);
    for (keel::u32 i = 0; i < n; ++i) {
        KEEL_TRY_ASSIGN(const keel::StringRef m, r.read_str());
        resp.matches.push_back(keel::String::from(m, alloc));
    }
    return resp;
}

[[nodiscard]] inline keel::Result<keel::ipc::Frame> encode_error_resp(
    keel::u32 req_id,
    keel::i32 code,
    keel::StringRef message,
    keel::Allocator* alloc = nullptr
) {
    keel::ipc::WireWriter w(alloc);
    w.write_i32(code);
    w.write_str(message);
    return w.finish_frame(keel::to_underlying(IdeMsgType::ErrorResp), req_id);
}

[[nodiscard]] inline keel::Result<ErrorResponse> decode_error_resp(
    keel::ByteRef payload,
    keel::Allocator* alloc = nullptr
) {
    keel::ipc::WireReader r(payload);
    ErrorResponse resp;
    KEEL_TRY_ASSIGN(resp.code, r.read_i32());
    KEEL_TRY_ASSIGN(const keel::StringRef msg, r.read_str());
    resp.message = keel::String::from(msg, alloc);
    return resp;
}

// ── Syntax Diagnostics Codecs ────────────────────────────────────────────────

[[nodiscard]] inline keel::Result<keel::ipc::Frame> encode_check_syntax_req(
    keel::u32 req_id,
    keel::StringRef code,
    keel::Allocator* alloc = nullptr
) {
    keel::ipc::WireWriter w(alloc);
    w.write_str(code);
    return w.finish_frame(keel::to_underlying(IdeMsgType::CheckSyntaxReq), req_id);
}

[[nodiscard]] inline keel::Result<CheckSyntaxRequest> decode_check_syntax_req(
    keel::ByteRef payload,
    keel::Allocator* alloc = nullptr
) {
    keel::ipc::WireReader r(payload);
    KEEL_TRY_ASSIGN(const keel::StringRef c, r.read_str());
    return CheckSyntaxRequest{keel::String::from(c, alloc)};
}

[[nodiscard]] inline keel::Result<keel::ipc::Frame> encode_check_syntax_resp(
    keel::u32 req_id,
    const CheckSyntaxResponse& resp,
    keel::Allocator* alloc = nullptr
) {
    keel::ipc::WireWriter w(alloc);
    w.write_u32(keel::as<keel::u32>(resp.diagnostics.size()));
    for (keel::usize i = 0u; i < resp.diagnostics.size(); ++i) {
        const WireDiagnostic& d = resp.diagnostics[i];
        w.write_u32(d.line);
        w.write_u32(d.col);
        w.write_u32(d.end_col);
        w.write_u8(keel::to_underlying(d.severity));
        w.write_str(d.code.as_ref());
        w.write_str(d.message.as_ref());
    }
    return w.finish_frame(keel::to_underlying(IdeMsgType::CheckSyntaxResp), req_id);
}

[[nodiscard]] inline keel::Result<CheckSyntaxResponse> decode_check_syntax_resp(
    keel::ByteRef payload,
    keel::Allocator* alloc = nullptr
) {
    keel::ipc::WireReader r(payload);
    KEEL_TRY_ASSIGN(const keel::u32 count, r.read_u32());
    if (count > 4096u) {
        return keel::Error{keel::ErrorCode::InvalidData, 0};
    }
    CheckSyntaxResponse resp;
    resp.diagnostics = keel::Array<WireDiagnostic>(alloc);
    resp.diagnostics.reserve(count);
    for (keel::u32 i = 0u; i < count; ++i) {
        WireDiagnostic d;
        KEEL_TRY_ASSIGN(d.line, r.read_u32());
        KEEL_TRY_ASSIGN(d.col, r.read_u32());
        KEEL_TRY_ASSIGN(d.end_col, r.read_u32());
        KEEL_TRY_ASSIGN(const keel::u8 sev_raw, r.read_u8());
        if (sev_raw > keel::to_underlying(WireDiagSeverity::Error)) {
            return keel::Error{keel::ErrorCode::InvalidData, 0};
        }
        d.severity = static_cast<WireDiagSeverity>(sev_raw);
        KEEL_TRY_ASSIGN(const keel::StringRef code_s, r.read_str());
        KEEL_TRY_ASSIGN(const keel::StringRef msg_s, r.read_str());
        d.code = keel::String::from(code_s, alloc);
        d.message = keel::String::from(msg_s, alloc);
        resp.diagnostics.push_back(keel::move(d));
    }
    return resp;
}

// ── Debugger Wire Codecs ─────────────────────────────────────────────────────

namespace detail {

inline void write_u16_array(keel::ipc::WireWriter& w, keel::ArrayRef<keel::u16> items) {
    w.write_u32(keel::as<keel::u32>(items.size()));
    for (keel::usize i = 0u; i < items.size(); ++i) {
        w.write_u16(items[i]);
    }
}

[[nodiscard]] inline keel::Result<keel::Array<keel::u16>> read_u16_array(
    keel::ipc::WireReader& r,
    keel::Allocator* alloc = nullptr
) {
    KEEL_TRY_ASSIGN(const keel::u32 n, r.read_u32());
    if (n > 65536u) {
        return keel::Error{keel::ErrorCode::InvalidData, 0};
    }
    keel::Array<keel::u16> out(alloc);
    out.reserve(n);
    for (keel::u32 i = 0u; i < n; ++i) {
        KEEL_TRY_ASSIGN(const keel::u16 v, r.read_u16());
        out.push_back(v);
    }
    return out;
}

inline void write_str_array(keel::ipc::WireWriter& w, keel::ArrayRef<keel::String> items) {
    w.write_u32(keel::as<keel::u32>(items.size()));
    for (keel::usize i = 0u; i < items.size(); ++i) {
        w.write_str(items[i].as_ref());
    }
}

[[nodiscard]] inline keel::Result<keel::Array<keel::String>> read_str_array(
    keel::ipc::WireReader& r,
    keel::Allocator* alloc = nullptr
) {
    KEEL_TRY_ASSIGN(const keel::u32 n, r.read_u32());
    if (n > 4096u) {
        return keel::Error{keel::ErrorCode::InvalidData, 0};
    }
    keel::Array<keel::String> out(alloc);
    out.reserve(n);
    for (keel::u32 i = 0u; i < n; ++i) {
        KEEL_TRY_ASSIGN(const keel::StringRef s, r.read_str());
        out.push_back(keel::String::from(s, alloc));
    }
    return out;
}

} // namespace detail

[[nodiscard]] inline keel::Result<keel::ipc::Frame> encode_debug_start_req(
    keel::u32 req_id,
    const DebugStartRequest& req,
    keel::Allocator* alloc = nullptr
) {
    keel::ipc::WireWriter w(alloc);
    w.write_str(req.code.as_ref());
    w.write_str(req.script_dir.as_ref());
    w.write_str(req.script_file.as_ref());
    detail::write_u16_array(w, req.breakpoints.as_ref());
    detail::write_str_array(w, req.watches.as_ref());
    w.write_bool(req.stop_on_error);
    w.write_bool(req.step_first_line);
    return w.finish_frame(keel::to_underlying(IdeMsgType::DebugStartReq), req_id);
}

[[nodiscard]] inline keel::Result<DebugStartRequest> decode_debug_start_req(
    keel::ByteRef payload,
    keel::Allocator* alloc = nullptr
) {
    keel::ipc::WireReader r(payload);
    DebugStartRequest req;
    KEEL_TRY_ASSIGN(const keel::StringRef code_s, r.read_str());
    KEEL_TRY_ASSIGN(const keel::StringRef dir_s, r.read_str());
    KEEL_TRY_ASSIGN(const keel::StringRef file_s, r.read_str());
    KEEL_TRY_ASSIGN(req.breakpoints, detail::read_u16_array(r, alloc));
    KEEL_TRY_ASSIGN(req.watches, detail::read_str_array(r, alloc));
    KEEL_TRY_ASSIGN(req.stop_on_error, r.read_bool());
    KEEL_TRY_ASSIGN(req.step_first_line, r.read_bool());
    req.code = keel::String::from(code_s, alloc);
    req.script_dir = keel::String::from(dir_s, alloc);
    req.script_file = keel::String::from(file_s, alloc);
    return req;
}

[[nodiscard]] inline keel::Result<keel::ipc::Frame> encode_debug_step_req(
    keel::u32 req_id,
    const DebugStepRequest& req,
    keel::Allocator* alloc = nullptr
) {
    keel::ipc::WireWriter w(alloc);
    w.write_u8(keel::to_underlying(req.action));
    detail::write_u16_array(w, req.breakpoints.as_ref());
    detail::write_str_array(w, req.watches.as_ref());
    w.write_bool(req.stop_on_error);
    return w.finish_frame(keel::to_underlying(IdeMsgType::DebugStepReq), req_id);
}

[[nodiscard]] inline keel::Result<DebugStepRequest> decode_debug_step_req(
    keel::ByteRef payload,
    keel::Allocator* alloc = nullptr
) {
    keel::ipc::WireReader r(payload);
    DebugStepRequest req;
    KEEL_TRY_ASSIGN(const keel::u8 act_raw, r.read_u8());
    if (act_raw > keel::to_underlying(WireDebugAction::Stop)) {
        return keel::Error{keel::ErrorCode::InvalidData, 0};
    }
    req.action = static_cast<WireDebugAction>(act_raw);
    KEEL_TRY_ASSIGN(req.breakpoints, detail::read_u16_array(r, alloc));
    KEEL_TRY_ASSIGN(req.watches, detail::read_str_array(r, alloc));
    KEEL_TRY_ASSIGN(req.stop_on_error, r.read_bool());
    return req;
}

[[nodiscard]] inline keel::Result<keel::ipc::Frame> encode_debug_select_frame_req(
    keel::u32 req_id,
    keel::u32 depth,
    keel::Allocator* alloc = nullptr
) {
    keel::ipc::WireWriter w(alloc);
    w.write_u32(depth);
    return w.finish_frame(keel::to_underlying(IdeMsgType::DebugSelectFrameReq), req_id);
}

[[nodiscard]] inline keel::Result<DebugSelectFrameRequest> decode_debug_select_frame_req(
    keel::ByteRef payload
) {
    keel::ipc::WireReader r(payload);
    KEEL_TRY_ASSIGN(const keel::u32 d, r.read_u32());
    return DebugSelectFrameRequest{d};
}

[[nodiscard]] inline keel::Result<keel::ipc::Frame> encode_debug_state_resp(
    keel::u32 req_id,
    const DebugStateResponse& resp,
    keel::Allocator* alloc = nullptr
) {
    keel::ipc::WireWriter w(alloc);
    w.write_bool(resp.paused);
    w.write_bool(resp.at_error_pause);
    w.write_u32(resp.line);
    w.write_u32(resp.col);
    w.write_u32(resp.selected_depth);
    w.write_str(resp.function_name.as_ref());
    w.write_str(resp.script_file.as_ref());
    w.write_u32(keel::as<keel::u32>(resp.frames.size()));
    for (keel::usize i = 0u; i < resp.frames.size(); ++i) {
        w.write_str(resp.frames[i].file.as_ref());
        w.write_str(resp.frames[i].function_name.as_ref());
        w.write_u32(resp.frames[i].line);
        w.write_u32(resp.frames[i].col);
    }
    w.write_u32(keel::as<keel::u32>(resp.watches.size()));
    for (keel::usize i = 0u; i < resp.watches.size(); ++i) {
        w.write_str(resp.watches[i].expr.as_ref());
        w.write_str(resp.watches[i].value.as_ref());
    }
    w.write_i32(resp.error_line);
    w.write_i32(resp.error_col);
    w.write_str(resp.error_id.as_ref());
    w.write_str(resp.error_msg.as_ref());
    return w.finish_frame(keel::to_underlying(IdeMsgType::DebugStateResp), req_id);
}

[[nodiscard]] inline keel::Result<DebugStateResponse> decode_debug_state_resp(
    keel::ByteRef payload,
    keel::Allocator* alloc = nullptr
) {
    keel::ipc::WireReader r(payload);
    DebugStateResponse resp;
    KEEL_TRY_ASSIGN(resp.paused, r.read_bool());
    KEEL_TRY_ASSIGN(resp.at_error_pause, r.read_bool());
    KEEL_TRY_ASSIGN(resp.line, r.read_u32());
    KEEL_TRY_ASSIGN(resp.col, r.read_u32());
    KEEL_TRY_ASSIGN(resp.selected_depth, r.read_u32());
    KEEL_TRY_ASSIGN(const keel::StringRef fn_s, r.read_str());
    KEEL_TRY_ASSIGN(const keel::StringRef sf_s, r.read_str());
    resp.function_name = keel::String::from(fn_s, alloc);
    resp.script_file = keel::String::from(sf_s, alloc);

    KEEL_TRY_ASSIGN(const keel::u32 nf, r.read_u32());
    if (nf > 4096u) {
        return keel::Error{keel::ErrorCode::InvalidData, 0};
    }
    resp.frames = keel::Array<WireStackFrame>(alloc);
    resp.frames.reserve(nf);
    for (keel::u32 i = 0u; i < nf; ++i) {
        WireStackFrame f;
        KEEL_TRY_ASSIGN(const keel::StringRef file_s, r.read_str());
        KEEL_TRY_ASSIGN(const keel::StringRef name_s, r.read_str());
        KEEL_TRY_ASSIGN(f.line, r.read_u32());
        KEEL_TRY_ASSIGN(f.col, r.read_u32());
        f.file = keel::String::from(file_s, alloc);
        f.function_name = keel::String::from(name_s, alloc);
        resp.frames.push_back(keel::move(f));
    }

    KEEL_TRY_ASSIGN(const keel::u32 nw, r.read_u32());
    if (nw > 4096u) {
        return keel::Error{keel::ErrorCode::InvalidData, 0};
    }
    resp.watches = keel::Array<WireWatchEntry>(alloc);
    resp.watches.reserve(nw);
    for (keel::u32 i = 0u; i < nw; ++i) {
        WireWatchEntry we;
        KEEL_TRY_ASSIGN(const keel::StringRef ex_s, r.read_str());
        KEEL_TRY_ASSIGN(const keel::StringRef val_s, r.read_str());
        we.expr = keel::String::from(ex_s, alloc);
        we.value = keel::String::from(val_s, alloc);
        resp.watches.push_back(keel::move(we));
    }

    KEEL_TRY_ASSIGN(resp.error_line, r.read_i32());
    KEEL_TRY_ASSIGN(resp.error_col, r.read_i32());
    KEEL_TRY_ASSIGN(const keel::StringRef eid_s, r.read_str());
    KEEL_TRY_ASSIGN(const keel::StringRef emsg_s, r.read_str());
    resp.error_id = keel::String::from(eid_s, alloc);
    resp.error_msg = keel::String::from(emsg_s, alloc);
    return resp;
}

[[nodiscard]] inline keel::Result<keel::ipc::Frame> encode_client_endpoint_resp(
    keel::u32 req_id,
    const ClientEndpointResponse& resp,
    keel::Allocator* alloc = nullptr
) {
    keel::ipc::WireWriter w(alloc);
    w.write_bool(resp.ok);
    w.write_str(resp.endpoint.as_ref());
    w.write_str(resp.error_msg.as_ref());
    return w.finish_frame(keel::to_underlying(IdeMsgType::ClientEndpointResp), req_id);
}

[[nodiscard]] inline keel::Result<ClientEndpointResponse> decode_client_endpoint_resp(
    keel::ByteRef payload,
    keel::Allocator* alloc = nullptr
) {
    keel::ipc::WireReader r(payload);
    ClientEndpointResponse resp;
    KEEL_TRY_ASSIGN(resp.ok, r.read_bool());
    KEEL_TRY_ASSIGN(const keel::StringRef ep_s, r.read_str());
    KEEL_TRY_ASSIGN(const keel::StringRef err_s, r.read_str());
    resp.endpoint = keel::String::from(ep_s, alloc);
    resp.error_msg = keel::String::from(err_s, alloc);
    return resp;
}

// ============================================================================
// Figure Graphics Protocol (LOD Scene Projection, Hit-Test, Interact, Export)
// ============================================================================

struct WireRgb {
    keel::u8 r = 0u;
    keel::u8 g = 0u;
    keel::u8 b = 0u;

    constexpr WireRgb() noexcept = default;
    constexpr WireRgb(keel::u8 rr, keel::u8 gg, keel::u8 bb) noexcept
        : r(rr), g(gg), b(bb) {}
};

enum class WireChartKind : keel::u8 {
    Line = 0u,
    Stairs = 1u,
    Stem = 2u,
    Area = 3u,
    ErrorBar = 4u,
    Scatter = 5u,
    Bar = 6u,
    Histogram = 7u,
    Histogram2 = 8u,
    BoxChart = 9u,
    Patch = 10u,
    Rectangle = 11u,
    Quiver = 12u,
    Surface = 13u,
    Contour = 14u,
    ImageIndexed = 15u,
    ImageRgb = 16u,
    Heatmap = 17u,
    Text = 18u,
    ConstantLine = 19u,
};

enum class WireLineStyle : keel::u8 {
    Solid = 0u,
    Dashed = 1u,
    Dotted = 2u,
    DashDot = 3u,
    None = 4u,
};

enum class WireColorMode : keel::u8 {
    Fixed = 0u,
    None = 1u,
    Flat = 2u,
    Interp = 3u,
    Auto = 4u,
};

enum class FigureInteractKind : keel::u8 {
    SetLimits = 0u,
    ResetView = 1u,
    SetView3D = 2u,
    SetGrid = 3u,
    ToggleLegend = 4u,
    ToggleColorbar = 5u,
    ToggleSeriesVisible = 6u,
    SetColormap = 7u,
    ClearFigure = 8u,
    CloseFigure = 9u,
};

enum class FigureExportFormat : keel::u8 {
    Png = 0u,
    Svg = 1u,
    Pdf = 2u,
    Eps = 3u,
    RgbaRaw = 4u,
};

struct WireFigureSummary {
    keel::i32 node_id = -1;
    keel::i32 number = 1;
    keel::u64 generation = 0u;
    bool visible = true;
    bool number_title = true;
    keel::u32 axes_count = 0u;
    keel::String name{};
    keel::String display_title{};

    [[nodiscard]] WireFigureSummary clone(keel::Allocator* alloc = nullptr) const {
        WireFigureSummary out;
        out.node_id = node_id;
        out.number = number;
        out.generation = generation;
        out.visible = visible;
        out.number_title = number_title;
        out.axes_count = axes_count;
        out.name = name.clone(alloc);
        out.display_title = display_title.clone(alloc);
        return out;
    }
};

struct FigureListResponse {
    keel::u64 scene_generation = 0u;
    keel::i32 current_figure_id = -1;
    keel::Array<WireFigureSummary> figures{};
};

struct WireAxesViewOverride {
    keel::i32 axes_node_id = -1;
    keel::u32 plot_width_px = 800u;
    keel::u32 plot_height_px = 500u;
    bool has_xlim = false;
    keel::f64 x_lo = 0.0;
    keel::f64 x_hi = 1.0;
    bool has_ylim = false;
    keel::f64 y_lo = 0.0;
    keel::f64 y_hi = 1.0;
    bool has_y2lim = false;
    keel::f64 y2_lo = 0.0;
    keel::f64 y2_hi = 1.0;
    bool has_zlim = false;
    keel::f64 z_lo = 0.0;
    keel::f64 z_hi = 1.0;
    bool has_rlim = false;
    keel::f64 r_lo = 0.0;
    keel::f64 r_hi = 1.0;
    bool has_view = false;
    keel::f64 view_az = -37.5;
    keel::f64 view_el = 30.0;
};

struct FigureViewRequest {
    keel::i32 fig_node_id = -1;
    keel::u32 viewport_w_px = 960u;
    keel::u32 viewport_h_px = 640u;
    keel::Array<WireAxesViewOverride> overrides{};
};

struct WireBoxSummary {
    keel::f64 x_pos = 1.0;
    keel::f64 box_width = 0.5;
    keel::f64 q1 = 0.0;
    keel::f64 median = 0.0;
    keel::f64 q3 = 0.0;
    keel::f64 whisker_lo = 0.0;
    keel::f64 whisker_hi = 0.0;
    keel::Array<keel::f64> outliers{};
};

struct WireSeriesData {
    keel::i32 node_id = -1;
    WireChartKind kind = WireChartKind::Line;
    bool visible = true;
    bool handle_visible = true;
    bool right_y_axis = false;
    bool is_3d = false;
    bool decimated = false;
    bool contour_filled = false;
    bool contour_at_zmin = false;
    bool bar_stacked = false;
    bool bar_horizontal = false;
    bool quiver_autoscale = true;
    bool font_bold = false;
    bool font_italic = false;
    keel::u8 halign = 0u;
    keel::u8 cdata_cols = 0u;
    keel::u64 raw_point_count = 0u;
    keel::u32 grid_rows = 0u;
    keel::u32 grid_cols = 0u;
    keel::u32 image_rows = 0u;
    keel::u32 image_cols = 0u;

    keel::String label{};
    keel::String marker{};

    keel::Array<keel::f64> x{};
    keel::Array<keel::f64> y{};
    keel::Array<keel::f64> z{};
    keel::Array<keel::f64> aux1{};
    keel::Array<keel::f64> aux2{};
    keel::Array<keel::f64> sizes{};
    keel::Array<keel::f64> cdata{};
    keel::Array<keel::u8> image_pixels{};
    keel::Array<WireBoxSummary> boxes{};

    WireRgb color{0u, 114u, 189u};
    WireRgb face_color{0u, 114u, 189u};
    WireRgb edge_color{38u, 38u, 38u};
    WireRgb marker_face_color{0u, 114u, 189u};
    WireRgb marker_edge_color{0u, 114u, 189u};
    WireColorMode face_mode = WireColorMode::Fixed;
    WireColorMode edge_mode = WireColorMode::Fixed;
    WireColorMode marker_face_mode = WireColorMode::None;
    WireColorMode marker_edge_mode = WireColorMode::Auto;
    WireLineStyle line_style = WireLineStyle::Solid;
    keel::f32 line_width = 1.0f;
    keel::f32 marker_size = 6.0f;
    keel::f32 face_alpha = 1.0f;
    keel::f64 bar_width = 0.8;
    keel::f64 base_value = 0.0;
    keel::f64 quiver_scale = 0.9;
    keel::f64 c_min = 0.0;
    keel::f64 c_max = 1.0;
    keel::f32 font_size = 10.0f;
};

struct WireLegendEntry {
    keel::i32 series_node_id = -1;
    bool series_visible = true;
    bool is_patch = false;
    WireRgb color{0u, 114u, 189u};
    WireRgb face_color{0u, 114u, 189u};
    WireColorMode face_mode = WireColorMode::Fixed;
    WireLineStyle line_style = WireLineStyle::Solid;
    keel::f32 line_width = 1.0f;
    keel::String marker{};
    keel::String label{};
};

struct WireAxesData {
    keel::i32 node_id = -1;
    bool is_heatmap = false;
    bool polar = false;
    bool is_3d = false;
    bool visible = true;
    bool box_on = true;
    bool x_grid = false;
    bool y_grid = false;
    bool z_grid = false;
    bool grid_minor = false;
    bool x_log = false;
    bool y_log = false;
    bool y2_log = false;
    bool z_log = false;
    bool x_reverse = false;
    bool y_reverse = false;
    bool z_reverse = false;
    bool yy_enabled = false;
    bool has_y_left_color = false;
    bool has_y_right_color = false;
    bool has_data_aspect = false;
    bool has_pba = false;
    bool theta_clockwise = false;
    bool colorbar_visible = false;
    bool legend_visible = false;
    bool legend_box_on = true;
    bool font_bold = false;
    bool font_italic = false;
    bool cell_label_visible = true;
    bool link_x = false;
    bool link_y = false;
    keel::i32 link_group_id = -1;

    keel::f64 pos_left = 0.13;
    keel::f64 pos_bottom = 0.11;
    keel::f64 pos_width = 0.775;
    keel::f64 pos_height = 0.815;

    keel::f64 x_lo = 0.0;
    keel::f64 x_hi = 1.0;
    keel::f64 y_lo = 0.0;
    keel::f64 y_hi = 1.0;
    keel::f64 y2_lo = 0.0;
    keel::f64 y2_hi = 1.0;
    keel::f64 z_lo = 0.0;
    keel::f64 z_hi = 1.0;
    keel::f64 r_lo = 0.0;
    keel::f64 r_hi = 1.0;
    keel::f64 c_lo = 0.0;
    keel::f64 c_hi = 1.0;

    keel::f64 auto_x_lo = 0.0;
    keel::f64 auto_x_hi = 1.0;
    keel::f64 auto_y_lo = 0.0;
    keel::f64 auto_y_hi = 1.0;
    keel::f64 auto_y2_lo = 0.0;
    keel::f64 auto_y2_hi = 1.0;
    keel::f64 auto_z_lo = 0.0;
    keel::f64 auto_z_hi = 1.0;
    keel::f64 auto_r_lo = 0.0;
    keel::f64 auto_r_hi = 1.0;

    keel::f64 dar_x = 1.0;
    keel::f64 dar_y = 1.0;
    keel::f64 dar_z = 1.0;
    keel::f64 pba_x = 1.0;
    keel::f64 pba_y = 1.0;
    keel::f64 pba_z = 1.0;

    keel::f64 view_az = 0.0;
    keel::f64 view_el = 90.0;
    keel::f64 r_axis_deg = 80.0;

    WireRgb y_left_color{38u, 38u, 38u};
    WireRgb y_right_color{217u, 83u, 25u};

    keel::f32 font_size = 10.0f;
    keel::f32 line_width = 0.75f;
    keel::f32 x_tick_rot = 0.0f;
    keel::f32 y_tick_rot = 0.0f;

    keel::String title{};
    keel::String subtitle{};
    keel::String xlabel{};
    keel::String ylabel{};
    keel::String ylabel2{};
    keel::String zlabel{};
    keel::String theta_zero_loc{};
    keel::String colormap_name{};
    keel::String colorbar_location{};
    keel::String colorbar_label{};
    keel::String legend_location{};

    keel::Array<keel::f64> x_ticks{};
    keel::Array<keel::f64> y_ticks{};
    keel::Array<keel::f64> z_ticks{};
    keel::Array<keel::f64> r_ticks{};
    keel::Array<keel::f64> theta_ticks{};
    keel::Array<keel::String> x_tick_labels{};
    keel::Array<keel::String> y_tick_labels{};
    keel::Array<keel::String> z_tick_labels{};
    keel::Array<keel::String> theta_tick_labels{};

    keel::Array<WireRgb> colormap_lut{};
    keel::Array<WireLegendEntry> legend_entries{};
    keel::Array<WireSeriesData> series{};
};

struct WireAnnotationData {
    keel::i32 node_id = -1;
    keel::String shape_type{};
    keel::f64 x1 = 0.0;
    keel::f64 y1 = 0.0;
    keel::f64 x2 = 0.1;
    keel::f64 y2 = 0.1;
    keel::String text{};
    WireRgb color{38u, 38u, 38u};
    WireRgb face_color{255u, 255u, 255u};
    bool has_face_color = false;
    keel::f32 font_size = 10.0f;
    bool font_bold = false;
    bool font_italic = false;
};

struct FigureViewResponse {
    bool ok = true;
    keel::String error_msg{};
    keel::i32 fig_node_id = -1;
    keel::i32 fig_number = 1;
    keel::i32 current_axes_id = -1;
    keel::u64 scene_generation = 0u;
    keel::f64 fig_width = 560.0;
    keel::f64 fig_height = 420.0;
    WireRgb bg_color{255u, 255u, 255u};
    keel::String name{};
    keel::String display_title{};
    keel::String super_title{};
    keel::f32 super_title_font_size = 14.0f;
    bool super_title_bold = true;
    keel::Array<WireAxesData> axes{};
    keel::Array<WireAnnotationData> annotations{};
};

struct FigureHitTestRequest {
    keel::i32 fig_node_id = -1;
    keel::i32 axes_node_id = -1;
    keel::f64 query_x = 0.0;
    keel::f64 query_y = 0.0;
    keel::f64 x_lo = 0.0;
    keel::f64 x_hi = 1.0;
    keel::f64 y_lo = 0.0;
    keel::f64 y_hi = 1.0;
    keel::f64 y2_lo = 0.0;
    keel::f64 y2_hi = 1.0;
    bool x_log = false;
    bool y_log = false;
    bool y2_log = false;
};

struct FigureHitTestResponse {
    bool found = false;
    keel::i32 series_node_id = -1;
    keel::u64 point_index = 0u;
    keel::f64 exact_x = 0.0;
    keel::f64 exact_y = 0.0;
    keel::f64 exact_z = 0.0;
    keel::f64 exact_c = 0.0;
    bool has_z = false;
    bool has_c = false;
    bool right_y_axis = false;
    WireRgb series_color{0u, 114u, 189u};
    keel::String series_label{};
};

struct FigureInteractRequest {
    FigureInteractKind kind = FigureInteractKind::SetLimits;
    keel::i32 fig_node_id = -1;
    keel::i32 axes_node_id = -1;
    keel::i32 target_node_id = -1;
    bool has_xlim = false;
    keel::f64 x_lo = 0.0;
    keel::f64 x_hi = 1.0;
    bool has_ylim = false;
    keel::f64 y_lo = 0.0;
    keel::f64 y_hi = 1.0;
    bool has_y2lim = false;
    keel::f64 y2_lo = 0.0;
    keel::f64 y2_hi = 1.0;
    bool has_zlim = false;
    keel::f64 z_lo = 0.0;
    keel::f64 z_hi = 1.0;
    bool has_rlim = false;
    keel::f64 r_lo = 0.0;
    keel::f64 r_hi = 1.0;
    keel::f64 view_az = -37.5;
    keel::f64 view_el = 30.0;
    bool flag_a = false;
    bool flag_b = false;
    keel::String str_param{};
};

struct FigureInteractResponse {
    bool ok = true;
    keel::u64 scene_generation = 0u;
    keel::String error_msg{};
};

struct FigureExportRequest {
    keel::i32 fig_node_id = -1;
    FigureExportFormat format = FigureExportFormat::Png;
    keel::u32 width_px = 1200u;
    keel::u32 height_px = 900u;
    keel::u32 dpi = 150u;
    bool return_bytes = false;
    keel::String file_path{};
};

struct FigureExportResponse {
    bool ok = true;
    keel::u32 width_px = 0u;
    keel::u32 height_px = 0u;
    keel::String file_path{};
    keel::String error_msg{};
    keel::Array<keel::u8> bytes{};
};

namespace detail {

inline void write_rgb(keel::ipc::WireWriter& w, WireRgb c) {
    w.write_u8(c.r);
    w.write_u8(c.g);
    w.write_u8(c.b);
}

[[nodiscard]] inline keel::Result<WireRgb> read_rgb(keel::ipc::WireReader& r) {
    WireRgb c;
    KEEL_TRY_ASSIGN(c.r, r.read_u8());
    KEEL_TRY_ASSIGN(c.g, r.read_u8());
    KEEL_TRY_ASSIGN(c.b, r.read_u8());
    return c;
}

inline void write_f64_vec(keel::ipc::WireWriter& w, keel::ArrayRef<keel::f64> v) {
    const keel::u32 n = keel::as<keel::u32>(v.size());
    w.write_u32(n);
    for (keel::u32 i = 0u; i < n; ++i) {
        w.write_f64(v[i]);
    }
}

[[nodiscard]] inline keel::Result<keel::Array<keel::f64>> read_f64_vec(
    keel::ipc::WireReader& r,
    keel::Allocator* alloc = nullptr
) {
    KEEL_TRY_ASSIGN(const keel::u32 n, r.read_u32());
    if (n > 16777216u) {
        return keel::Error{keel::ErrorCode::InvalidData, 0};
    }
    keel::Array<keel::f64> out(alloc);
    out.reserve(n);
    for (keel::u32 i = 0u; i < n; ++i) {
        KEEL_TRY_ASSIGN(const keel::f64 val, r.read_f64());
        out.push_back(val);
    }
    return out;
}

inline void write_str_vec(keel::ipc::WireWriter& w, keel::ArrayRef<keel::String> v) {
    w.write_u32(keel::as<keel::u32>(v.size()));
    for (keel::usize i = 0u; i < v.size(); ++i) {
        w.write_str(v[i].as_ref());
    }
}

[[nodiscard]] inline keel::Result<keel::Array<keel::String>> read_str_vec(
    keel::ipc::WireReader& r,
    keel::Allocator* alloc = nullptr
) {
    KEEL_TRY_ASSIGN(const keel::u32 n, r.read_u32());
    if (n > 262144u) {
        return keel::Error{keel::ErrorCode::InvalidData, 0};
    }
    keel::Array<keel::String> out(alloc);
    out.reserve(n);
    for (keel::u32 i = 0u; i < n; ++i) {
        KEEL_TRY_ASSIGN(const keel::StringRef s, r.read_str());
        out.push_back(keel::String::from(s, alloc));
    }
    return out;
}

inline void write_series(keel::ipc::WireWriter& w, const WireSeriesData& s) {
    w.write_i32(s.node_id);
    w.write_u8(keel::to_underlying(s.kind));
    w.write_bool(s.visible);
    w.write_bool(s.handle_visible);
    w.write_bool(s.right_y_axis);
    w.write_bool(s.is_3d);
    w.write_bool(s.decimated);
    w.write_bool(s.contour_filled);
    w.write_bool(s.contour_at_zmin);
    w.write_bool(s.bar_stacked);
    w.write_bool(s.bar_horizontal);
    w.write_bool(s.quiver_autoscale);
    w.write_bool(s.font_bold);
    w.write_bool(s.font_italic);
    w.write_u8(s.halign);
    w.write_u8(s.cdata_cols);
    w.write_u64(s.raw_point_count);
    w.write_u32(s.grid_rows);
    w.write_u32(s.grid_cols);
    w.write_u32(s.image_rows);
    w.write_u32(s.image_cols);

    w.write_str(s.label.as_ref());
    w.write_str(s.marker.as_ref());

    write_f64_vec(w, s.x.as_ref());
    write_f64_vec(w, s.y.as_ref());
    write_f64_vec(w, s.z.as_ref());
    write_f64_vec(w, s.aux1.as_ref());
    write_f64_vec(w, s.aux2.as_ref());
    write_f64_vec(w, s.sizes.as_ref());
    write_f64_vec(w, s.cdata.as_ref());
    w.write_blob(s.image_pixels.as_ref());

    w.write_u32(keel::as<keel::u32>(s.boxes.size()));
    for (keel::usize i = 0u; i < s.boxes.size(); ++i) {
        const WireBoxSummary& b = s.boxes[i];
        w.write_f64(b.x_pos);
        w.write_f64(b.box_width);
        w.write_f64(b.q1);
        w.write_f64(b.median);
        w.write_f64(b.q3);
        w.write_f64(b.whisker_lo);
        w.write_f64(b.whisker_hi);
        write_f64_vec(w, b.outliers.as_ref());
    }

    write_rgb(w, s.color);
    write_rgb(w, s.face_color);
    write_rgb(w, s.edge_color);
    write_rgb(w, s.marker_face_color);
    write_rgb(w, s.marker_edge_color);
    w.write_u8(keel::to_underlying(s.face_mode));
    w.write_u8(keel::to_underlying(s.edge_mode));
    w.write_u8(keel::to_underlying(s.marker_face_mode));
    w.write_u8(keel::to_underlying(s.marker_edge_mode));
    w.write_u8(keel::to_underlying(s.line_style));
    w.write_f32(s.line_width);
    w.write_f32(s.marker_size);
    w.write_f32(s.face_alpha);
    w.write_f64(s.bar_width);
    w.write_f64(s.base_value);
    w.write_f64(s.quiver_scale);
    w.write_f64(s.c_min);
    w.write_f64(s.c_max);
    w.write_f32(s.font_size);
}

[[nodiscard]] inline keel::Result<WireSeriesData> read_series(
    keel::ipc::WireReader& r,
    keel::Allocator* alloc = nullptr
) {
    WireSeriesData s;
    KEEL_TRY_ASSIGN(s.node_id, r.read_i32());
    KEEL_TRY_ASSIGN(const keel::u8 kind_raw, r.read_u8());
    if (kind_raw > keel::to_underlying(WireChartKind::ConstantLine)) {
        return keel::Error{keel::ErrorCode::InvalidData, 0};
    }
    s.kind = static_cast<WireChartKind>(kind_raw);
    KEEL_TRY_ASSIGN(s.visible, r.read_bool());
    KEEL_TRY_ASSIGN(s.handle_visible, r.read_bool());
    KEEL_TRY_ASSIGN(s.right_y_axis, r.read_bool());
    KEEL_TRY_ASSIGN(s.is_3d, r.read_bool());
    KEEL_TRY_ASSIGN(s.decimated, r.read_bool());
    KEEL_TRY_ASSIGN(s.contour_filled, r.read_bool());
    KEEL_TRY_ASSIGN(s.contour_at_zmin, r.read_bool());
    KEEL_TRY_ASSIGN(s.bar_stacked, r.read_bool());
    KEEL_TRY_ASSIGN(s.bar_horizontal, r.read_bool());
    KEEL_TRY_ASSIGN(s.quiver_autoscale, r.read_bool());
    KEEL_TRY_ASSIGN(s.font_bold, r.read_bool());
    KEEL_TRY_ASSIGN(s.font_italic, r.read_bool());
    KEEL_TRY_ASSIGN(s.halign, r.read_u8());
    KEEL_TRY_ASSIGN(s.cdata_cols, r.read_u8());
    KEEL_TRY_ASSIGN(s.raw_point_count, r.read_u64());
    KEEL_TRY_ASSIGN(s.grid_rows, r.read_u32());
    KEEL_TRY_ASSIGN(s.grid_cols, r.read_u32());
    KEEL_TRY_ASSIGN(s.image_rows, r.read_u32());
    KEEL_TRY_ASSIGN(s.image_cols, r.read_u32());

    KEEL_TRY_ASSIGN(const keel::StringRef lbl, r.read_str());
    KEEL_TRY_ASSIGN(const keel::StringRef mk, r.read_str());
    s.label = keel::String::from(lbl, alloc);
    s.marker = keel::String::from(mk, alloc);

    KEEL_TRY_ASSIGN(s.x, read_f64_vec(r, alloc));
    KEEL_TRY_ASSIGN(s.y, read_f64_vec(r, alloc));
    KEEL_TRY_ASSIGN(s.z, read_f64_vec(r, alloc));
    KEEL_TRY_ASSIGN(s.aux1, read_f64_vec(r, alloc));
    KEEL_TRY_ASSIGN(s.aux2, read_f64_vec(r, alloc));
    KEEL_TRY_ASSIGN(s.sizes, read_f64_vec(r, alloc));
    KEEL_TRY_ASSIGN(s.cdata, read_f64_vec(r, alloc));
    KEEL_TRY_ASSIGN(const keel::ByteRef px_bytes, r.read_blob());
    s.image_pixels = keel::Array<keel::u8>(alloc);
    if (!px_bytes.empty()) {
        s.image_pixels.append(px_bytes);
    }

    KEEL_TRY_ASSIGN(const keel::u32 n_boxes, r.read_u32());
    if (n_boxes > 65536u) {
        return keel::Error{keel::ErrorCode::InvalidData, 0};
    }
    s.boxes = keel::Array<WireBoxSummary>(alloc);
    s.boxes.reserve(n_boxes);
    for (keel::u32 i = 0u; i < n_boxes; ++i) {
        WireBoxSummary b;
        KEEL_TRY_ASSIGN(b.x_pos, r.read_f64());
        KEEL_TRY_ASSIGN(b.box_width, r.read_f64());
        KEEL_TRY_ASSIGN(b.q1, r.read_f64());
        KEEL_TRY_ASSIGN(b.median, r.read_f64());
        KEEL_TRY_ASSIGN(b.q3, r.read_f64());
        KEEL_TRY_ASSIGN(b.whisker_lo, r.read_f64());
        KEEL_TRY_ASSIGN(b.whisker_hi, r.read_f64());
        KEEL_TRY_ASSIGN(b.outliers, read_f64_vec(r, alloc));
        s.boxes.push_back(keel::move(b));
    }

    KEEL_TRY_ASSIGN(s.color, read_rgb(r));
    KEEL_TRY_ASSIGN(s.face_color, read_rgb(r));
    KEEL_TRY_ASSIGN(s.edge_color, read_rgb(r));
    KEEL_TRY_ASSIGN(s.marker_face_color, read_rgb(r));
    KEEL_TRY_ASSIGN(s.marker_edge_color, read_rgb(r));
    KEEL_TRY_ASSIGN(const keel::u8 fm, r.read_u8());
    KEEL_TRY_ASSIGN(const keel::u8 em, r.read_u8());
    KEEL_TRY_ASSIGN(const keel::u8 mfm, r.read_u8());
    KEEL_TRY_ASSIGN(const keel::u8 mem, r.read_u8());
    KEEL_TRY_ASSIGN(const keel::u8 ls, r.read_u8());
    if (fm > keel::to_underlying(WireColorMode::Auto) ||
        em > keel::to_underlying(WireColorMode::Auto) ||
        mfm > keel::to_underlying(WireColorMode::Auto) ||
        mem > keel::to_underlying(WireColorMode::Auto) ||
        ls > keel::to_underlying(WireLineStyle::None)) {
        return keel::Error{keel::ErrorCode::InvalidData, 0};
    }
    s.face_mode = static_cast<WireColorMode>(fm);
    s.edge_mode = static_cast<WireColorMode>(em);
    s.marker_face_mode = static_cast<WireColorMode>(mfm);
    s.marker_edge_mode = static_cast<WireColorMode>(mem);
    s.line_style = static_cast<WireLineStyle>(ls);
    KEEL_TRY_ASSIGN(s.line_width, r.read_f32());
    KEEL_TRY_ASSIGN(s.marker_size, r.read_f32());
    KEEL_TRY_ASSIGN(s.face_alpha, r.read_f32());
    KEEL_TRY_ASSIGN(s.bar_width, r.read_f64());
    KEEL_TRY_ASSIGN(s.base_value, r.read_f64());
    KEEL_TRY_ASSIGN(s.quiver_scale, r.read_f64());
    KEEL_TRY_ASSIGN(s.c_min, r.read_f64());
    KEEL_TRY_ASSIGN(s.c_max, r.read_f64());
    KEEL_TRY_ASSIGN(s.font_size, r.read_f32());
    return s;
}

inline void write_axes(keel::ipc::WireWriter& w, const WireAxesData& ax) {
    w.write_i32(ax.node_id);
    w.write_bool(ax.is_heatmap);
    w.write_bool(ax.polar);
    w.write_bool(ax.is_3d);
    w.write_bool(ax.visible);
    w.write_bool(ax.box_on);
    w.write_bool(ax.x_grid);
    w.write_bool(ax.y_grid);
    w.write_bool(ax.z_grid);
    w.write_bool(ax.grid_minor);
    w.write_bool(ax.x_log);
    w.write_bool(ax.y_log);
    w.write_bool(ax.y2_log);
    w.write_bool(ax.z_log);
    w.write_bool(ax.x_reverse);
    w.write_bool(ax.y_reverse);
    w.write_bool(ax.z_reverse);
    w.write_bool(ax.yy_enabled);
    w.write_bool(ax.has_y_left_color);
    w.write_bool(ax.has_y_right_color);
    w.write_bool(ax.has_data_aspect);
    w.write_bool(ax.has_pba);
    w.write_bool(ax.theta_clockwise);
    w.write_bool(ax.colorbar_visible);
    w.write_bool(ax.legend_visible);
    w.write_bool(ax.legend_box_on);
    w.write_bool(ax.font_bold);
    w.write_bool(ax.font_italic);
    w.write_bool(ax.cell_label_visible);
    w.write_bool(ax.link_x);
    w.write_bool(ax.link_y);
    w.write_i32(ax.link_group_id);

    w.write_f64(ax.pos_left);
    w.write_f64(ax.pos_bottom);
    w.write_f64(ax.pos_width);
    w.write_f64(ax.pos_height);

    w.write_f64(ax.x_lo);
    w.write_f64(ax.x_hi);
    w.write_f64(ax.y_lo);
    w.write_f64(ax.y_hi);
    w.write_f64(ax.y2_lo);
    w.write_f64(ax.y2_hi);
    w.write_f64(ax.z_lo);
    w.write_f64(ax.z_hi);
    w.write_f64(ax.r_lo);
    w.write_f64(ax.r_hi);
    w.write_f64(ax.c_lo);
    w.write_f64(ax.c_hi);

    w.write_f64(ax.auto_x_lo);
    w.write_f64(ax.auto_x_hi);
    w.write_f64(ax.auto_y_lo);
    w.write_f64(ax.auto_y_hi);
    w.write_f64(ax.auto_y2_lo);
    w.write_f64(ax.auto_y2_hi);
    w.write_f64(ax.auto_z_lo);
    w.write_f64(ax.auto_z_hi);
    w.write_f64(ax.auto_r_lo);
    w.write_f64(ax.auto_r_hi);

    w.write_f64(ax.dar_x);
    w.write_f64(ax.dar_y);
    w.write_f64(ax.dar_z);
    w.write_f64(ax.pba_x);
    w.write_f64(ax.pba_y);
    w.write_f64(ax.pba_z);

    w.write_f64(ax.view_az);
    w.write_f64(ax.view_el);
    w.write_f64(ax.r_axis_deg);

    write_rgb(w, ax.y_left_color);
    write_rgb(w, ax.y_right_color);

    w.write_f32(ax.font_size);
    w.write_f32(ax.line_width);
    w.write_f32(ax.x_tick_rot);
    w.write_f32(ax.y_tick_rot);

    w.write_str(ax.title.as_ref());
    w.write_str(ax.subtitle.as_ref());
    w.write_str(ax.xlabel.as_ref());
    w.write_str(ax.ylabel.as_ref());
    w.write_str(ax.ylabel2.as_ref());
    w.write_str(ax.zlabel.as_ref());
    w.write_str(ax.theta_zero_loc.as_ref());
    w.write_str(ax.colormap_name.as_ref());
    w.write_str(ax.colorbar_location.as_ref());
    w.write_str(ax.colorbar_label.as_ref());
    w.write_str(ax.legend_location.as_ref());

    write_f64_vec(w, ax.x_ticks.as_ref());
    write_f64_vec(w, ax.y_ticks.as_ref());
    write_f64_vec(w, ax.z_ticks.as_ref());
    write_f64_vec(w, ax.r_ticks.as_ref());
    write_f64_vec(w, ax.theta_ticks.as_ref());
    write_str_vec(w, ax.x_tick_labels.as_ref());
    write_str_vec(w, ax.y_tick_labels.as_ref());
    write_str_vec(w, ax.z_tick_labels.as_ref());
    write_str_vec(w, ax.theta_tick_labels.as_ref());

    w.write_u32(keel::as<keel::u32>(ax.colormap_lut.size()));
    for (keel::usize i = 0u; i < ax.colormap_lut.size(); ++i) {
        write_rgb(w, ax.colormap_lut[i]);
    }

    w.write_u32(keel::as<keel::u32>(ax.legend_entries.size()));
    for (keel::usize i = 0u; i < ax.legend_entries.size(); ++i) {
        const WireLegendEntry& le = ax.legend_entries[i];
        w.write_i32(le.series_node_id);
        w.write_bool(le.series_visible);
        w.write_bool(le.is_patch);
        write_rgb(w, le.color);
        write_rgb(w, le.face_color);
        w.write_u8(keel::to_underlying(le.face_mode));
        w.write_u8(keel::to_underlying(le.line_style));
        w.write_f32(le.line_width);
        w.write_str(le.marker.as_ref());
        w.write_str(le.label.as_ref());
    }

    w.write_u32(keel::as<keel::u32>(ax.series.size()));
    for (keel::usize i = 0u; i < ax.series.size(); ++i) {
        write_series(w, ax.series[i]);
    }
}

[[nodiscard]] inline keel::Result<WireAxesData> read_axes(
    keel::ipc::WireReader& r,
    keel::Allocator* alloc = nullptr
) {
    WireAxesData ax;
    KEEL_TRY_ASSIGN(ax.node_id, r.read_i32());
    KEEL_TRY_ASSIGN(ax.is_heatmap, r.read_bool());
    KEEL_TRY_ASSIGN(ax.polar, r.read_bool());
    KEEL_TRY_ASSIGN(ax.is_3d, r.read_bool());
    KEEL_TRY_ASSIGN(ax.visible, r.read_bool());
    KEEL_TRY_ASSIGN(ax.box_on, r.read_bool());
    KEEL_TRY_ASSIGN(ax.x_grid, r.read_bool());
    KEEL_TRY_ASSIGN(ax.y_grid, r.read_bool());
    KEEL_TRY_ASSIGN(ax.z_grid, r.read_bool());
    KEEL_TRY_ASSIGN(ax.grid_minor, r.read_bool());
    KEEL_TRY_ASSIGN(ax.x_log, r.read_bool());
    KEEL_TRY_ASSIGN(ax.y_log, r.read_bool());
    KEEL_TRY_ASSIGN(ax.y2_log, r.read_bool());
    KEEL_TRY_ASSIGN(ax.z_log, r.read_bool());
    KEEL_TRY_ASSIGN(ax.x_reverse, r.read_bool());
    KEEL_TRY_ASSIGN(ax.y_reverse, r.read_bool());
    KEEL_TRY_ASSIGN(ax.z_reverse, r.read_bool());
    KEEL_TRY_ASSIGN(ax.yy_enabled, r.read_bool());
    KEEL_TRY_ASSIGN(ax.has_y_left_color, r.read_bool());
    KEEL_TRY_ASSIGN(ax.has_y_right_color, r.read_bool());
    KEEL_TRY_ASSIGN(ax.has_data_aspect, r.read_bool());
    KEEL_TRY_ASSIGN(ax.has_pba, r.read_bool());
    KEEL_TRY_ASSIGN(ax.theta_clockwise, r.read_bool());
    KEEL_TRY_ASSIGN(ax.colorbar_visible, r.read_bool());
    KEEL_TRY_ASSIGN(ax.legend_visible, r.read_bool());
    KEEL_TRY_ASSIGN(ax.legend_box_on, r.read_bool());
    KEEL_TRY_ASSIGN(ax.font_bold, r.read_bool());
    KEEL_TRY_ASSIGN(ax.font_italic, r.read_bool());
    KEEL_TRY_ASSIGN(ax.cell_label_visible, r.read_bool());
    KEEL_TRY_ASSIGN(ax.link_x, r.read_bool());
    KEEL_TRY_ASSIGN(ax.link_y, r.read_bool());
    KEEL_TRY_ASSIGN(ax.link_group_id, r.read_i32());

    KEEL_TRY_ASSIGN(ax.pos_left, r.read_f64());
    KEEL_TRY_ASSIGN(ax.pos_bottom, r.read_f64());
    KEEL_TRY_ASSIGN(ax.pos_width, r.read_f64());
    KEEL_TRY_ASSIGN(ax.pos_height, r.read_f64());

    KEEL_TRY_ASSIGN(ax.x_lo, r.read_f64());
    KEEL_TRY_ASSIGN(ax.x_hi, r.read_f64());
    KEEL_TRY_ASSIGN(ax.y_lo, r.read_f64());
    KEEL_TRY_ASSIGN(ax.y_hi, r.read_f64());
    KEEL_TRY_ASSIGN(ax.y2_lo, r.read_f64());
    KEEL_TRY_ASSIGN(ax.y2_hi, r.read_f64());
    KEEL_TRY_ASSIGN(ax.z_lo, r.read_f64());
    KEEL_TRY_ASSIGN(ax.z_hi, r.read_f64());
    KEEL_TRY_ASSIGN(ax.r_lo, r.read_f64());
    KEEL_TRY_ASSIGN(ax.r_hi, r.read_f64());
    KEEL_TRY_ASSIGN(ax.c_lo, r.read_f64());
    KEEL_TRY_ASSIGN(ax.c_hi, r.read_f64());

    KEEL_TRY_ASSIGN(ax.auto_x_lo, r.read_f64());
    KEEL_TRY_ASSIGN(ax.auto_x_hi, r.read_f64());
    KEEL_TRY_ASSIGN(ax.auto_y_lo, r.read_f64());
    KEEL_TRY_ASSIGN(ax.auto_y_hi, r.read_f64());
    KEEL_TRY_ASSIGN(ax.auto_y2_lo, r.read_f64());
    KEEL_TRY_ASSIGN(ax.auto_y2_hi, r.read_f64());
    KEEL_TRY_ASSIGN(ax.auto_z_lo, r.read_f64());
    KEEL_TRY_ASSIGN(ax.auto_z_hi, r.read_f64());
    KEEL_TRY_ASSIGN(ax.auto_r_lo, r.read_f64());
    KEEL_TRY_ASSIGN(ax.auto_r_hi, r.read_f64());

    KEEL_TRY_ASSIGN(ax.dar_x, r.read_f64());
    KEEL_TRY_ASSIGN(ax.dar_y, r.read_f64());
    KEEL_TRY_ASSIGN(ax.dar_z, r.read_f64());
    KEEL_TRY_ASSIGN(ax.pba_x, r.read_f64());
    KEEL_TRY_ASSIGN(ax.pba_y, r.read_f64());
    KEEL_TRY_ASSIGN(ax.pba_z, r.read_f64());

    KEEL_TRY_ASSIGN(ax.view_az, r.read_f64());
    KEEL_TRY_ASSIGN(ax.view_el, r.read_f64());
    KEEL_TRY_ASSIGN(ax.r_axis_deg, r.read_f64());

    KEEL_TRY_ASSIGN(ax.y_left_color, read_rgb(r));
    KEEL_TRY_ASSIGN(ax.y_right_color, read_rgb(r));

    KEEL_TRY_ASSIGN(ax.font_size, r.read_f32());
    KEEL_TRY_ASSIGN(ax.line_width, r.read_f32());
    KEEL_TRY_ASSIGN(ax.x_tick_rot, r.read_f32());
    KEEL_TRY_ASSIGN(ax.y_tick_rot, r.read_f32());

    auto read_s = [&](keel::String& dst) -> keel::Result<void> {
        KEEL_TRY_ASSIGN(const keel::StringRef sr, r.read_str());
        dst = keel::String::from(sr, alloc);
        return {};
    };
    KEEL_TRY(read_s(ax.title));
    KEEL_TRY(read_s(ax.subtitle));
    KEEL_TRY(read_s(ax.xlabel));
    KEEL_TRY(read_s(ax.ylabel));
    KEEL_TRY(read_s(ax.ylabel2));
    KEEL_TRY(read_s(ax.zlabel));
    KEEL_TRY(read_s(ax.theta_zero_loc));
    KEEL_TRY(read_s(ax.colormap_name));
    KEEL_TRY(read_s(ax.colorbar_location));
    KEEL_TRY(read_s(ax.colorbar_label));
    KEEL_TRY(read_s(ax.legend_location));

    KEEL_TRY_ASSIGN(ax.x_ticks, read_f64_vec(r, alloc));
    KEEL_TRY_ASSIGN(ax.y_ticks, read_f64_vec(r, alloc));
    KEEL_TRY_ASSIGN(ax.z_ticks, read_f64_vec(r, alloc));
    KEEL_TRY_ASSIGN(ax.r_ticks, read_f64_vec(r, alloc));
    KEEL_TRY_ASSIGN(ax.theta_ticks, read_f64_vec(r, alloc));
    KEEL_TRY_ASSIGN(ax.x_tick_labels, read_str_vec(r, alloc));
    KEEL_TRY_ASSIGN(ax.y_tick_labels, read_str_vec(r, alloc));
    KEEL_TRY_ASSIGN(ax.z_tick_labels, read_str_vec(r, alloc));
    KEEL_TRY_ASSIGN(ax.theta_tick_labels, read_str_vec(r, alloc));

    KEEL_TRY_ASSIGN(const keel::u32 n_lut, r.read_u32());
    if (n_lut > 4096u) {
        return keel::Error{keel::ErrorCode::InvalidData, 0};
    }
    ax.colormap_lut = keel::Array<WireRgb>(alloc);
    ax.colormap_lut.reserve(n_lut);
    for (keel::u32 i = 0u; i < n_lut; ++i) {
        KEEL_TRY_ASSIGN(const WireRgb c, read_rgb(r));
        ax.colormap_lut.push_back(c);
    }

    KEEL_TRY_ASSIGN(const keel::u32 n_leg, r.read_u32());
    if (n_leg > 4096u) {
        return keel::Error{keel::ErrorCode::InvalidData, 0};
    }
    ax.legend_entries = keel::Array<WireLegendEntry>(alloc);
    ax.legend_entries.reserve(n_leg);
    for (keel::u32 i = 0u; i < n_leg; ++i) {
        WireLegendEntry le;
        KEEL_TRY_ASSIGN(le.series_node_id, r.read_i32());
        KEEL_TRY_ASSIGN(le.series_visible, r.read_bool());
        KEEL_TRY_ASSIGN(le.is_patch, r.read_bool());
        KEEL_TRY_ASSIGN(le.color, read_rgb(r));
        KEEL_TRY_ASSIGN(le.face_color, read_rgb(r));
        KEEL_TRY_ASSIGN(const keel::u8 fm, r.read_u8());
        KEEL_TRY_ASSIGN(const keel::u8 ls, r.read_u8());
        if (fm > keel::to_underlying(WireColorMode::Auto) ||
            ls > keel::to_underlying(WireLineStyle::None)) {
            return keel::Error{keel::ErrorCode::InvalidData, 0};
        }
        le.face_mode = static_cast<WireColorMode>(fm);
        le.line_style = static_cast<WireLineStyle>(ls);
        KEEL_TRY_ASSIGN(le.line_width, r.read_f32());
        KEEL_TRY(read_s(le.marker));
        KEEL_TRY(read_s(le.label));
        ax.legend_entries.push_back(keel::move(le));
    }

    KEEL_TRY_ASSIGN(const keel::u32 n_ser, r.read_u32());
    if (n_ser > 16384u) {
        return keel::Error{keel::ErrorCode::InvalidData, 0};
    }
    ax.series = keel::Array<WireSeriesData>(alloc);
    ax.series.reserve(n_ser);
    for (keel::u32 i = 0u; i < n_ser; ++i) {
        KEEL_TRY_ASSIGN(WireSeriesData sd, read_series(r, alloc));
        ax.series.push_back(keel::move(sd));
    }
    return ax;
}

} // namespace detail

// ── FigureListResp ───────────────────────────────────────────────────────────

[[nodiscard]] inline keel::Result<keel::ipc::Frame> encode_figure_list_resp(
    keel::u32 req_id,
    const FigureListResponse& resp,
    keel::Allocator* alloc = nullptr
) {
    keel::ipc::WireWriter w(alloc);
    w.write_u64(resp.scene_generation);
    w.write_i32(resp.current_figure_id);
    w.write_u32(keel::as<keel::u32>(resp.figures.size()));
    for (keel::usize i = 0u; i < resp.figures.size(); ++i) {
        const WireFigureSummary& f = resp.figures[i];
        w.write_i32(f.node_id);
        w.write_i32(f.number);
        w.write_u64(f.generation);
        w.write_bool(f.visible);
        w.write_bool(f.number_title);
        w.write_u32(f.axes_count);
        w.write_str(f.name.as_ref());
        w.write_str(f.display_title.as_ref());
    }
    return w.finish_frame(keel::to_underlying(IdeMsgType::FigureListResp), req_id);
}

[[nodiscard]] inline keel::Result<FigureListResponse> decode_figure_list_resp(
    keel::ByteRef payload,
    keel::Allocator* alloc = nullptr
) {
    keel::ipc::WireReader r(payload);
    FigureListResponse out;
    KEEL_TRY_ASSIGN(out.scene_generation, r.read_u64());
    KEEL_TRY_ASSIGN(out.current_figure_id, r.read_i32());
    KEEL_TRY_ASSIGN(const keel::u32 n, r.read_u32());
    if (n > 4096u) {
        return keel::Error{keel::ErrorCode::InvalidData, 0};
    }
    out.figures = keel::Array<WireFigureSummary>(alloc);
    out.figures.reserve(n);
    for (keel::u32 i = 0u; i < n; ++i) {
        WireFigureSummary f;
        KEEL_TRY_ASSIGN(f.node_id, r.read_i32());
        KEEL_TRY_ASSIGN(f.number, r.read_i32());
        KEEL_TRY_ASSIGN(f.generation, r.read_u64());
        KEEL_TRY_ASSIGN(f.visible, r.read_bool());
        KEEL_TRY_ASSIGN(f.number_title, r.read_bool());
        KEEL_TRY_ASSIGN(f.axes_count, r.read_u32());
        KEEL_TRY_ASSIGN(const keel::StringRef nm, r.read_str());
        KEEL_TRY_ASSIGN(const keel::StringRef dt, r.read_str());
        f.name = keel::String::from(nm, alloc);
        f.display_title = keel::String::from(dt, alloc);
        out.figures.push_back(keel::move(f));
    }
    return out;
}

// ── QueryFigureViewReq / FigureViewResp ──────────────────────────────────────

[[nodiscard]] inline keel::Result<keel::ipc::Frame> encode_figure_view_req(
    keel::u32 req_id,
    const FigureViewRequest& req,
    keel::Allocator* alloc = nullptr
) {
    keel::ipc::WireWriter w(alloc);
    w.write_i32(req.fig_node_id);
    w.write_u32(req.viewport_w_px);
    w.write_u32(req.viewport_h_px);
    w.write_u32(keel::as<keel::u32>(req.overrides.size()));
    for (keel::usize i = 0u; i < req.overrides.size(); ++i) {
        const WireAxesViewOverride& ov = req.overrides[i];
        w.write_i32(ov.axes_node_id);
        w.write_u32(ov.plot_width_px);
        w.write_u32(ov.plot_height_px);
        w.write_bool(ov.has_xlim);
        w.write_f64(ov.x_lo);
        w.write_f64(ov.x_hi);
        w.write_bool(ov.has_ylim);
        w.write_f64(ov.y_lo);
        w.write_f64(ov.y_hi);
        w.write_bool(ov.has_y2lim);
        w.write_f64(ov.y2_lo);
        w.write_f64(ov.y2_hi);
        w.write_bool(ov.has_zlim);
        w.write_f64(ov.z_lo);
        w.write_f64(ov.z_hi);
        w.write_bool(ov.has_rlim);
        w.write_f64(ov.r_lo);
        w.write_f64(ov.r_hi);
        w.write_bool(ov.has_view);
        w.write_f64(ov.view_az);
        w.write_f64(ov.view_el);
    }
    return w.finish_frame(keel::to_underlying(IdeMsgType::QueryFigureViewReq), req_id);
}

[[nodiscard]] inline keel::Result<FigureViewRequest> decode_figure_view_req(
    keel::ByteRef payload,
    keel::Allocator* alloc = nullptr
) {
    keel::ipc::WireReader r(payload);
    FigureViewRequest req;
    KEEL_TRY_ASSIGN(req.fig_node_id, r.read_i32());
    KEEL_TRY_ASSIGN(req.viewport_w_px, r.read_u32());
    KEEL_TRY_ASSIGN(req.viewport_h_px, r.read_u32());
    KEEL_TRY_ASSIGN(const keel::u32 n, r.read_u32());
    if (n > 1024u) {
        return keel::Error{keel::ErrorCode::InvalidData, 0};
    }
    req.overrides = keel::Array<WireAxesViewOverride>(alloc);
    req.overrides.reserve(n);
    for (keel::u32 i = 0u; i < n; ++i) {
        WireAxesViewOverride ov;
        KEEL_TRY_ASSIGN(ov.axes_node_id, r.read_i32());
        KEEL_TRY_ASSIGN(ov.plot_width_px, r.read_u32());
        KEEL_TRY_ASSIGN(ov.plot_height_px, r.read_u32());
        KEEL_TRY_ASSIGN(ov.has_xlim, r.read_bool());
        KEEL_TRY_ASSIGN(ov.x_lo, r.read_f64());
        KEEL_TRY_ASSIGN(ov.x_hi, r.read_f64());
        KEEL_TRY_ASSIGN(ov.has_ylim, r.read_bool());
        KEEL_TRY_ASSIGN(ov.y_lo, r.read_f64());
        KEEL_TRY_ASSIGN(ov.y_hi, r.read_f64());
        KEEL_TRY_ASSIGN(ov.has_y2lim, r.read_bool());
        KEEL_TRY_ASSIGN(ov.y2_lo, r.read_f64());
        KEEL_TRY_ASSIGN(ov.y2_hi, r.read_f64());
        KEEL_TRY_ASSIGN(ov.has_zlim, r.read_bool());
        KEEL_TRY_ASSIGN(ov.z_lo, r.read_f64());
        KEEL_TRY_ASSIGN(ov.z_hi, r.read_f64());
        KEEL_TRY_ASSIGN(ov.has_rlim, r.read_bool());
        KEEL_TRY_ASSIGN(ov.r_lo, r.read_f64());
        KEEL_TRY_ASSIGN(ov.r_hi, r.read_f64());
        KEEL_TRY_ASSIGN(ov.has_view, r.read_bool());
        KEEL_TRY_ASSIGN(ov.view_az, r.read_f64());
        KEEL_TRY_ASSIGN(ov.view_el, r.read_f64());
        req.overrides.push_back(ov);
    }
    return req;
}

[[nodiscard]] inline keel::Result<keel::ipc::Frame> encode_figure_view_resp(
    keel::u32 req_id,
    const FigureViewResponse& resp,
    keel::Allocator* alloc = nullptr
) {
    keel::ipc::WireWriter w(alloc);
    w.write_bool(resp.ok);
    w.write_str(resp.error_msg.as_ref());
    if (!resp.ok) {
        return w.finish_frame(keel::to_underlying(IdeMsgType::FigureViewResp), req_id);
    }
    w.write_i32(resp.fig_node_id);
    w.write_i32(resp.fig_number);
    w.write_i32(resp.current_axes_id);
    w.write_u64(resp.scene_generation);
    w.write_f64(resp.fig_width);
    w.write_f64(resp.fig_height);
    detail::write_rgb(w, resp.bg_color);
    w.write_str(resp.name.as_ref());
    w.write_str(resp.display_title.as_ref());
    w.write_str(resp.super_title.as_ref());
    w.write_f32(resp.super_title_font_size);
    w.write_bool(resp.super_title_bold);

    w.write_u32(keel::as<keel::u32>(resp.axes.size()));
    for (keel::usize i = 0u; i < resp.axes.size(); ++i) {
        detail::write_axes(w, resp.axes[i]);
    }

    w.write_u32(keel::as<keel::u32>(resp.annotations.size()));
    for (keel::usize i = 0u; i < resp.annotations.size(); ++i) {
        const WireAnnotationData& an = resp.annotations[i];
        w.write_i32(an.node_id);
        w.write_str(an.shape_type.as_ref());
        w.write_f64(an.x1);
        w.write_f64(an.y1);
        w.write_f64(an.x2);
        w.write_f64(an.y2);
        w.write_str(an.text.as_ref());
        detail::write_rgb(w, an.color);
        detail::write_rgb(w, an.face_color);
        w.write_bool(an.has_face_color);
        w.write_f32(an.font_size);
        w.write_bool(an.font_bold);
        w.write_bool(an.font_italic);
    }
    return w.finish_frame(keel::to_underlying(IdeMsgType::FigureViewResp), req_id);
}

[[nodiscard]] inline keel::Result<FigureViewResponse> decode_figure_view_resp(
    keel::ByteRef payload,
    keel::Allocator* alloc = nullptr
) {
    keel::ipc::WireReader r(payload);
    FigureViewResponse resp;
    KEEL_TRY_ASSIGN(resp.ok, r.read_bool());
    KEEL_TRY_ASSIGN(const keel::StringRef err_s, r.read_str());
    resp.error_msg = keel::String::from(err_s, alloc);
    if (!resp.ok) {
        return resp;
    }
    KEEL_TRY_ASSIGN(resp.fig_node_id, r.read_i32());
    KEEL_TRY_ASSIGN(resp.fig_number, r.read_i32());
    KEEL_TRY_ASSIGN(resp.current_axes_id, r.read_i32());
    KEEL_TRY_ASSIGN(resp.scene_generation, r.read_u64());
    KEEL_TRY_ASSIGN(resp.fig_width, r.read_f64());
    KEEL_TRY_ASSIGN(resp.fig_height, r.read_f64());
    KEEL_TRY_ASSIGN(resp.bg_color, detail::read_rgb(r));
    KEEL_TRY_ASSIGN(const keel::StringRef nm, r.read_str());
    KEEL_TRY_ASSIGN(const keel::StringRef dt, r.read_str());
    KEEL_TRY_ASSIGN(const keel::StringRef st, r.read_str());
    resp.name = keel::String::from(nm, alloc);
    resp.display_title = keel::String::from(dt, alloc);
    resp.super_title = keel::String::from(st, alloc);
    KEEL_TRY_ASSIGN(resp.super_title_font_size, r.read_f32());
    KEEL_TRY_ASSIGN(resp.super_title_bold, r.read_bool());

    KEEL_TRY_ASSIGN(const keel::u32 n_ax, r.read_u32());
    if (n_ax > 1024u) {
        return keel::Error{keel::ErrorCode::InvalidData, 0};
    }
    resp.axes = keel::Array<WireAxesData>(alloc);
    resp.axes.reserve(n_ax);
    for (keel::u32 i = 0u; i < n_ax; ++i) {
        KEEL_TRY_ASSIGN(WireAxesData ax, detail::read_axes(r, alloc));
        resp.axes.push_back(keel::move(ax));
    }

    KEEL_TRY_ASSIGN(const keel::u32 n_an, r.read_u32());
    if (n_an > 4096u) {
        return keel::Error{keel::ErrorCode::InvalidData, 0};
    }
    resp.annotations = keel::Array<WireAnnotationData>(alloc);
    resp.annotations.reserve(n_an);
    for (keel::u32 i = 0u; i < n_an; ++i) {
        WireAnnotationData an;
        KEEL_TRY_ASSIGN(an.node_id, r.read_i32());
        KEEL_TRY_ASSIGN(const keel::StringRef sht, r.read_str());
        an.shape_type = keel::String::from(sht, alloc);
        KEEL_TRY_ASSIGN(an.x1, r.read_f64());
        KEEL_TRY_ASSIGN(an.y1, r.read_f64());
        KEEL_TRY_ASSIGN(an.x2, r.read_f64());
        KEEL_TRY_ASSIGN(an.y2, r.read_f64());
        KEEL_TRY_ASSIGN(const keel::StringRef txt, r.read_str());
        an.text = keel::String::from(txt, alloc);
        KEEL_TRY_ASSIGN(an.color, detail::read_rgb(r));
        KEEL_TRY_ASSIGN(an.face_color, detail::read_rgb(r));
        KEEL_TRY_ASSIGN(an.has_face_color, r.read_bool());
        KEEL_TRY_ASSIGN(an.font_size, r.read_f32());
        KEEL_TRY_ASSIGN(an.font_bold, r.read_bool());
        KEEL_TRY_ASSIGN(an.font_italic, r.read_bool());
        resp.annotations.push_back(keel::move(an));
    }
    return resp;
}

// ── FigureHitTestReq / FigureHitTestResp ─────────────────────────────────────

[[nodiscard]] inline keel::Result<keel::ipc::Frame> encode_figure_hit_test_req(
    keel::u32 req_id,
    const FigureHitTestRequest& req,
    keel::Allocator* alloc = nullptr
) {
    keel::ipc::WireWriter w(alloc);
    w.write_i32(req.fig_node_id);
    w.write_i32(req.axes_node_id);
    w.write_f64(req.query_x);
    w.write_f64(req.query_y);
    w.write_f64(req.x_lo);
    w.write_f64(req.x_hi);
    w.write_f64(req.y_lo);
    w.write_f64(req.y_hi);
    w.write_f64(req.y2_lo);
    w.write_f64(req.y2_hi);
    w.write_bool(req.x_log);
    w.write_bool(req.y_log);
    w.write_bool(req.y2_log);
    return w.finish_frame(keel::to_underlying(IdeMsgType::FigureHitTestReq), req_id);
}

[[nodiscard]] inline keel::Result<FigureHitTestRequest> decode_figure_hit_test_req(keel::ByteRef payload) {
    keel::ipc::WireReader r(payload);
    FigureHitTestRequest req;
    KEEL_TRY_ASSIGN(req.fig_node_id, r.read_i32());
    KEEL_TRY_ASSIGN(req.axes_node_id, r.read_i32());
    KEEL_TRY_ASSIGN(req.query_x, r.read_f64());
    KEEL_TRY_ASSIGN(req.query_y, r.read_f64());
    KEEL_TRY_ASSIGN(req.x_lo, r.read_f64());
    KEEL_TRY_ASSIGN(req.x_hi, r.read_f64());
    KEEL_TRY_ASSIGN(req.y_lo, r.read_f64());
    KEEL_TRY_ASSIGN(req.y_hi, r.read_f64());
    KEEL_TRY_ASSIGN(req.y2_lo, r.read_f64());
    KEEL_TRY_ASSIGN(req.y2_hi, r.read_f64());
    KEEL_TRY_ASSIGN(req.x_log, r.read_bool());
    KEEL_TRY_ASSIGN(req.y_log, r.read_bool());
    KEEL_TRY_ASSIGN(req.y2_log, r.read_bool());
    return req;
}

[[nodiscard]] inline keel::Result<keel::ipc::Frame> encode_figure_hit_test_resp(
    keel::u32 req_id,
    const FigureHitTestResponse& resp,
    keel::Allocator* alloc = nullptr
) {
    keel::ipc::WireWriter w(alloc);
    w.write_bool(resp.found);
    w.write_i32(resp.series_node_id);
    w.write_u64(resp.point_index);
    w.write_f64(resp.exact_x);
    w.write_f64(resp.exact_y);
    w.write_f64(resp.exact_z);
    w.write_f64(resp.exact_c);
    w.write_bool(resp.has_z);
    w.write_bool(resp.has_c);
    w.write_bool(resp.right_y_axis);
    detail::write_rgb(w, resp.series_color);
    w.write_str(resp.series_label.as_ref());
    return w.finish_frame(keel::to_underlying(IdeMsgType::FigureHitTestResp), req_id);
}

[[nodiscard]] inline keel::Result<FigureHitTestResponse> decode_figure_hit_test_resp(
    keel::ByteRef payload,
    keel::Allocator* alloc = nullptr
) {
    keel::ipc::WireReader r(payload);
    FigureHitTestResponse resp;
    KEEL_TRY_ASSIGN(resp.found, r.read_bool());
    KEEL_TRY_ASSIGN(resp.series_node_id, r.read_i32());
    KEEL_TRY_ASSIGN(resp.point_index, r.read_u64());
    KEEL_TRY_ASSIGN(resp.exact_x, r.read_f64());
    KEEL_TRY_ASSIGN(resp.exact_y, r.read_f64());
    KEEL_TRY_ASSIGN(resp.exact_z, r.read_f64());
    KEEL_TRY_ASSIGN(resp.exact_c, r.read_f64());
    KEEL_TRY_ASSIGN(resp.has_z, r.read_bool());
    KEEL_TRY_ASSIGN(resp.has_c, r.read_bool());
    KEEL_TRY_ASSIGN(resp.right_y_axis, r.read_bool());
    KEEL_TRY_ASSIGN(resp.series_color, detail::read_rgb(r));
    KEEL_TRY_ASSIGN(const keel::StringRef lbl, r.read_str());
    resp.series_label = keel::String::from(lbl, alloc);
    return resp;
}

// ── FigureInteractReq / FigureInteractResp ───────────────────────────────────

[[nodiscard]] inline keel::Result<keel::ipc::Frame> encode_figure_interact_req(
    keel::u32 req_id,
    const FigureInteractRequest& req,
    keel::Allocator* alloc = nullptr
) {
    keel::ipc::WireWriter w(alloc);
    w.write_u8(keel::to_underlying(req.kind));
    w.write_i32(req.fig_node_id);
    w.write_i32(req.axes_node_id);
    w.write_i32(req.target_node_id);
    w.write_bool(req.has_xlim);
    w.write_f64(req.x_lo);
    w.write_f64(req.x_hi);
    w.write_bool(req.has_ylim);
    w.write_f64(req.y_lo);
    w.write_f64(req.y_hi);
    w.write_bool(req.has_y2lim);
    w.write_f64(req.y2_lo);
    w.write_f64(req.y2_hi);
    w.write_bool(req.has_zlim);
    w.write_f64(req.z_lo);
    w.write_f64(req.z_hi);
    w.write_bool(req.has_rlim);
    w.write_f64(req.r_lo);
    w.write_f64(req.r_hi);
    w.write_f64(req.view_az);
    w.write_f64(req.view_el);
    w.write_bool(req.flag_a);
    w.write_bool(req.flag_b);
    w.write_str(req.str_param.as_ref());
    return w.finish_frame(keel::to_underlying(IdeMsgType::FigureInteractReq), req_id);
}

[[nodiscard]] inline keel::Result<FigureInteractRequest> decode_figure_interact_req(
    keel::ByteRef payload,
    keel::Allocator* alloc = nullptr
) {
    keel::ipc::WireReader r(payload);
    FigureInteractRequest req;
    KEEL_TRY_ASSIGN(const keel::u8 kr, r.read_u8());
    if (kr > keel::to_underlying(FigureInteractKind::CloseFigure)) {
        return keel::Error{keel::ErrorCode::InvalidData, 0};
    }
    req.kind = static_cast<FigureInteractKind>(kr);
    KEEL_TRY_ASSIGN(req.fig_node_id, r.read_i32());
    KEEL_TRY_ASSIGN(req.axes_node_id, r.read_i32());
    KEEL_TRY_ASSIGN(req.target_node_id, r.read_i32());
    KEEL_TRY_ASSIGN(req.has_xlim, r.read_bool());
    KEEL_TRY_ASSIGN(req.x_lo, r.read_f64());
    KEEL_TRY_ASSIGN(req.x_hi, r.read_f64());
    KEEL_TRY_ASSIGN(req.has_ylim, r.read_bool());
    KEEL_TRY_ASSIGN(req.y_lo, r.read_f64());
    KEEL_TRY_ASSIGN(req.y_hi, r.read_f64());
    KEEL_TRY_ASSIGN(req.has_y2lim, r.read_bool());
    KEEL_TRY_ASSIGN(req.y2_lo, r.read_f64());
    KEEL_TRY_ASSIGN(req.y2_hi, r.read_f64());
    KEEL_TRY_ASSIGN(req.has_zlim, r.read_bool());
    KEEL_TRY_ASSIGN(req.z_lo, r.read_f64());
    KEEL_TRY_ASSIGN(req.z_hi, r.read_f64());
    KEEL_TRY_ASSIGN(req.has_rlim, r.read_bool());
    KEEL_TRY_ASSIGN(req.r_lo, r.read_f64());
    KEEL_TRY_ASSIGN(req.r_hi, r.read_f64());
    KEEL_TRY_ASSIGN(req.view_az, r.read_f64());
    KEEL_TRY_ASSIGN(req.view_el, r.read_f64());
    KEEL_TRY_ASSIGN(req.flag_a, r.read_bool());
    KEEL_TRY_ASSIGN(req.flag_b, r.read_bool());
    KEEL_TRY_ASSIGN(const keel::StringRef sp, r.read_str());
    req.str_param = keel::String::from(sp, alloc);
    return req;
}

[[nodiscard]] inline keel::Result<keel::ipc::Frame> encode_figure_interact_resp(
    keel::u32 req_id,
    const FigureInteractResponse& resp,
    keel::Allocator* alloc = nullptr
) {
    keel::ipc::WireWriter w(alloc);
    w.write_bool(resp.ok);
    w.write_u64(resp.scene_generation);
    w.write_str(resp.error_msg.as_ref());
    return w.finish_frame(keel::to_underlying(IdeMsgType::FigureInteractResp), req_id);
}

[[nodiscard]] inline keel::Result<FigureInteractResponse> decode_figure_interact_resp(
    keel::ByteRef payload,
    keel::Allocator* alloc = nullptr
) {
    keel::ipc::WireReader r(payload);
    FigureInteractResponse resp;
    KEEL_TRY_ASSIGN(resp.ok, r.read_bool());
    KEEL_TRY_ASSIGN(resp.scene_generation, r.read_u64());
    KEEL_TRY_ASSIGN(const keel::StringRef es, r.read_str());
    resp.error_msg = keel::String::from(es, alloc);
    return resp;
}

// ── FigureExportReq / FigureExportResp ───────────────────────────────────────

[[nodiscard]] inline keel::Result<keel::ipc::Frame> encode_figure_export_req(
    keel::u32 req_id,
    const FigureExportRequest& req,
    keel::Allocator* alloc = nullptr
) {
    keel::ipc::WireWriter w(alloc);
    w.write_i32(req.fig_node_id);
    w.write_u8(keel::to_underlying(req.format));
    w.write_u32(req.width_px);
    w.write_u32(req.height_px);
    w.write_u32(req.dpi);
    w.write_bool(req.return_bytes);
    w.write_str(req.file_path.as_ref());
    return w.finish_frame(keel::to_underlying(IdeMsgType::FigureExportReq), req_id);
}

[[nodiscard]] inline keel::Result<FigureExportRequest> decode_figure_export_req(
    keel::ByteRef payload,
    keel::Allocator* alloc = nullptr
) {
    keel::ipc::WireReader r(payload);
    FigureExportRequest req;
    KEEL_TRY_ASSIGN(req.fig_node_id, r.read_i32());
    KEEL_TRY_ASSIGN(const keel::u8 fm, r.read_u8());
    if (fm > keel::to_underlying(FigureExportFormat::RgbaRaw)) {
        return keel::Error{keel::ErrorCode::InvalidData, 0};
    }
    req.format = static_cast<FigureExportFormat>(fm);
    KEEL_TRY_ASSIGN(req.width_px, r.read_u32());
    KEEL_TRY_ASSIGN(req.height_px, r.read_u32());
    KEEL_TRY_ASSIGN(req.dpi, r.read_u32());
    KEEL_TRY_ASSIGN(req.return_bytes, r.read_bool());
    KEEL_TRY_ASSIGN(const keel::StringRef fp, r.read_str());
    req.file_path = keel::String::from(fp, alloc);
    return req;
}

[[nodiscard]] inline keel::Result<keel::ipc::Frame> encode_figure_export_resp(
    keel::u32 req_id,
    const FigureExportResponse& resp,
    keel::Allocator* alloc = nullptr
) {
    keel::ipc::WireWriter w(alloc);
    w.write_bool(resp.ok);
    w.write_u32(resp.width_px);
    w.write_u32(resp.height_px);
    w.write_str(resp.file_path.as_ref());
    w.write_str(resp.error_msg.as_ref());
    w.write_blob(resp.bytes.as_ref());
    return w.finish_frame(keel::to_underlying(IdeMsgType::FigureExportResp), req_id);
}

[[nodiscard]] inline keel::Result<FigureExportResponse> decode_figure_export_resp(
    keel::ByteRef payload,
    keel::Allocator* alloc = nullptr
) {
    keel::ipc::WireReader r(payload);
    FigureExportResponse resp;
    KEEL_TRY_ASSIGN(resp.ok, r.read_bool());
    KEEL_TRY_ASSIGN(resp.width_px, r.read_u32());
    KEEL_TRY_ASSIGN(resp.height_px, r.read_u32());
    KEEL_TRY_ASSIGN(const keel::StringRef fp, r.read_str());
    KEEL_TRY_ASSIGN(const keel::StringRef es, r.read_str());
    resp.file_path = keel::String::from(fp, alloc);
    resp.error_msg = keel::String::from(es, alloc);
    KEEL_TRY_ASSIGN(const keel::ByteRef b, r.read_blob());
    resp.bytes = keel::Array<keel::u8>(alloc);
    if (!b.empty()) {
        resp.bytes.append(b);
    }
    return resp;
}

} // namespace numkit::ide
