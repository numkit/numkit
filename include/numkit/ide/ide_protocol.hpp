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

struct EvalResponse {
    bool ok = true;
    bool cancelled = false;
    keel::i32 error_line = 0;
    keel::i32 error_col = 0;
    keel::String error_id{};
    keel::String error_msg{};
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

struct WireStackFrame {
    keel::String function_name{};
    keel::u32 line = 0u;
    keel::u32 col = 0u;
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
    out.error_id = keel::String::from(eid, alloc);
    out.error_msg = keel::String::from(emsg, alloc);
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
        KEEL_TRY_ASSIGN(const keel::StringRef name_s, r.read_str());
        KEEL_TRY_ASSIGN(f.line, r.read_u32());
        KEEL_TRY_ASSIGN(f.col, r.read_u32());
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

} // namespace numkit::ide
