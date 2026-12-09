// src/bundle/crypto_digest.cpp
//
// Native implementation of java.security.MessageDigest backed by keel::crypto::Digest.

#include <keel/arena.h>
#include <keel/array.h>
#include <keel/core.h>
#include <keel/crypto.h>
#include <keel/format.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/smart_ptr.h>
#include <keel/string.h>

#include <numkit/sys/bind.hpp>
#include <numkit/sys/plugin.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/object.hpp>

namespace numkit {

namespace {

inline constexpr const char *kMessageDigestClass = "java.security.MessageDigest";

struct MessageDigestPayload final : NativePayload {
    keel::crypto::Digest digest;

    explicit MessageDigestPayload(keel::crypto::Digest d) noexcept : digest(d) {}

    keel::Arc<NativePayload> clone(keel::Allocator *alloc = nullptr) const override
    {
        return keel::make_arc_in<MessageDigestPayload>(alloc, digest);
    }

    keel::StringRef concreteClassName() const noexcept override { return kMessageDigestClass; }
};

MessageDigestPayload &requirePayload(Value &self, const char *methodName)
{
    if (auto *st = self.objectStateMut(); st && st->native) {
        if (st->native->concreteClassName() == kMessageDigestClass) {
            return *static_cast<MessageDigestPayload *>(st->native.get());
        }
    }
    const auto msg = keel::format("{}: invalid {} handle", methodName, kMessageDigestClass);
    throw Error(msg.c_str(), 0, 0, methodName, "", "nk:MessageDigest:invalidHandle");
}

const MessageDigestPayload &requirePayloadConst(const Value &self, const char *methodName)
{
    if (const auto *st = self.objectStateConst(); st && st->native) {
        if (st->native->concreteClassName() == kMessageDigestClass) {
            return *static_cast<const MessageDigestPayload *>(st->native.get());
        }
    }
    const auto msg = keel::format("{}: invalid {} handle", methodName, kMessageDigestClass);
    throw Error(msg.c_str(), 0, 0, methodName, "", "nk:MessageDigest:invalidHandle");
}

void extractBytes(const Value &val, keel::Array<keel::u8> &out, const char *caller)
{
    const ValueType vt = val.type();
    if (vt == ValueType::UINT8) {
        const keel::usize n = val.numel();
        const keel::u8 *src = val.uint8Data();
        out.reserve(n);
        for (keel::usize i = 0u; i < n; ++i) out.push_back(src[i]);
        return;
    }
    if (vt == ValueType::INT8) {
        const keel::usize n = val.numel();
        const keel::i8 *src = val.int8Data();
        out.reserve(n);
        for (keel::usize i = 0u; i < n; ++i) out.push_back(keel::as<keel::u8>(src[i]));
        return;
    }
    if (val.isText()) {
        const keel::String s = val.toString();
        out.reserve(s.size());
        for (keel::usize i = 0u; i < s.size(); ++i) out.push_back(keel::as<keel::u8>(s[i]));
        return;
    }
    if (val.isNumeric() || val.isLogical()) {
        const keel::usize n = val.numel();
        keel::ArenaTemp scratch = keel::get_scratch();
        const auto dv = val.viewDouble(scratch);
        out.reserve(n);
        for (keel::usize i = 0u; i < n; ++i) {
            const keel::i64 v = keel::as<keel::i64>(dv[i]);
            out.push_back(keel::as<keel::u8>(v & 0xFF));
        }
        return;
    }
    const auto msg = keel::format("{}: expected byte array (uint8, int8, char, or numeric)", caller);
    throw Error(msg.c_str(), 0, 0, caller, "", "nk:MessageDigest:invalidInput");
}

Value makeMessageDigestObject(keel::crypto::Digest d, keel::Allocator *mr)
{
    auto st = keel::make_arc_in<ObjectState>(mr);
    st->native = keel::make_arc_in<MessageDigestPayload>(mr, d);
    return Value::object(kMessageDigestClass, keel::move(st), true, mr);
}

Value finalizeToInt8Column(keel::crypto::Digest &d, keel::Allocator *mr)
{
    const keel::usize sz = d.output_size();
    Value out = Value::matrix(sz, 1u, ValueType::INT8, mr);
    auto *dst = reinterpret_cast<keel::u8 *>(out.int8DataMut());
    (void)d.finalize_into(keel::MutByteRef(dst, sz));
    return out;
}

void rt_messageDigestGetInstance(keel::ArrayRef<Value> args,
                                  keel::usize nargout,
                                  keel::MutArrayRef<Value> outs,
                                  CallContext &ctx)
{
    (void)nargout;
    argcheck::checkNargin(args.size(), 1u, 2u, "java.security.MessageDigest.getInstance");
    if (!args[0].isText()) {
        throw Error("java.security.MessageDigest.getInstance: algorithm name must be a char vector or string",
                    0, 0, "java.security.MessageDigest.getInstance", "",
                    "nk:MessageDigest:invalidAlgorithmType");
    }
    const keel::String algStr = args[0].toString();
    auto d = keel::crypto::Digest::create(algStr.as_ref());
    if (!d.is_ok()) {
        const auto msg = keel::format(
            "java.security.MessageDigest.getInstance: unsupported digest algorithm '{}' "
            "(supported: MD2, MD5, SHA-1, SHA-224, SHA-256, SHA-384, SHA-512)",
            algStr);
        throw Error(msg.c_str(), 0, 0, "java.security.MessageDigest.getInstance", "",
                    "nk:MessageDigest:NoSuchAlgorithmException");
    }
    keel::Allocator *mr = ctx.engine ? ctx.engine->allocator() : nullptr;
    outs[0] = makeMessageDigestObject(*d, mr);
}

void rt_messageDigestIsEqual(keel::ArrayRef<Value> args,
                              keel::usize nargout,
                              keel::MutArrayRef<Value> outs,
                              CallContext &ctx)
{
    (void)nargout;
    argcheck::checkNargin(args.size(), 2u, 2u, "java.security.MessageDigest.isEqual");
    keel::Allocator *mr = ctx.engine ? ctx.engine->allocator() : nullptr;
    keel::Array<keel::u8> a(mr);
    keel::Array<keel::u8> b(mr);
    extractBytes(args[0], a, "java.security.MessageDigest.isEqual");
    extractBytes(args[1], b, "java.security.MessageDigest.isEqual");
    const bool eq = keel::crypto::ct_equal(a.as_ref(), b.as_ref());
    outs[0] = Value::logicalScalar(eq, mr);
}

} // namespace

void registerCryptoBuiltins(PluginContext &ctx)
{
    if (!ctx.findClass(kMessageDigestClass)) {
        keel::Allocator *clsAlloc = ctx.allocator();

        BuiltinClass md;
        md.name = keel::String::from(kMessageDigestClass, clsAlloc);
        md.isHandle = true;
        md.dispText = [](const Value &obj) -> keel::String {
            if (const auto *st = obj.objectStateConst(); st && st->native) {
                if (st->native->concreteClassName() == kMessageDigestClass) {
                    const auto *p = static_cast<const MessageDigestPayload *>(st->native.get());
                    return keel::format("  {} Message Digest (keel::crypto)\n",
                                        p->digest.algorithm_name());
                }
            }
            return keel::String::from("  java.security.MessageDigest\n");
        };

        md.methods.put(
            keel::String("update", clsAlloc),
            [](Value &self, keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>,
               CallContext &cctx) {
                argcheck::checkNargin(args.size(), 1u, 3u, "MessageDigest.update");
                if (args.size() == 2u) {
                    throw Error("MessageDigest.update: expected 1 argument (bytes) or 3 arguments (bytes, offset, len)",
                                0, 0, "MessageDigest.update", "", "nk:MessageDigest:nargin");
                }
                auto &payload = requirePayload(self, "MessageDigest.update");
                keel::Allocator *mr = cctx.engine ? cctx.engine->allocator() : nullptr;
                keel::Array<keel::u8> bytes(mr);
                extractBytes(args[0], bytes, "MessageDigest.update");
                if (args.size() == 1u) {
                    payload.digest.update(bytes.as_ref());
                    return;
                }
                const keel::f64 offF = args[1].toScalar();
                const keel::f64 lenF = args[2].toScalar();
                if (!keel::is_finite(offF) || !keel::is_finite(lenF) || offF < 0.0 || lenF < 0.0) {
                    throw Error("MessageDigest.update: offset and len must be non-negative finite integers",
                                0, 0, "MessageDigest.update", "", "nk:MessageDigest:invalidRange");
                }
                const keel::usize off = keel::as<keel::usize>(offF);
                const keel::usize len = keel::as<keel::usize>(lenF);
                if (off > bytes.size() || len > bytes.size() - off) {
                    throw Error("MessageDigest.update: [offset, offset+len) exceeds input buffer size",
                                0, 0, "MessageDigest.update", "", "nk:MessageDigest:indexOutOfBounds");
                }
                payload.digest.update(keel::ByteRef(bytes.data() + off, len));
            });

        md.methods.put(
            keel::String("digest", clsAlloc),
            [](Value &self, keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs,
               CallContext &cctx) {
                argcheck::checkNargin(args.size(), 0u, 1u, "MessageDigest.digest");
                auto &payload = requirePayload(self, "MessageDigest.digest");
                keel::Allocator *mr = cctx.engine ? cctx.engine->allocator() : nullptr;
                if (args.size() == 1u) {
                    keel::Array<keel::u8> bytes(mr);
                    extractBytes(args[0], bytes, "MessageDigest.digest");
                    payload.digest.update(bytes.as_ref());
                }
                outs[0] = finalizeToInt8Column(payload.digest, mr);
            });

        md.methods.put(
            keel::String("reset", clsAlloc),
            [](Value &self, keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value>,
               CallContext &) {
                argcheck::checkNargin(args.size(), 0u, 0u, "MessageDigest.reset");
                auto &payload = requirePayload(self, "MessageDigest.reset");
                payload.digest.reset();
            });

        md.methods.put(
            keel::String("getAlgorithm", clsAlloc),
            [](Value &self, keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs,
               CallContext &cctx) {
                argcheck::checkNargin(args.size(), 0u, 0u, "MessageDigest.getAlgorithm");
                const auto &payload = requirePayloadConst(self, "MessageDigest.getAlgorithm");
                keel::Allocator *mr = cctx.engine ? cctx.engine->allocator() : nullptr;
                outs[0] = Value::fromString(payload.digest.algorithm_name(), mr);
            });

        md.methods.put(
            keel::String("getDigestLength", clsAlloc),
            [](Value &self, keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs,
               CallContext &cctx) {
                argcheck::checkNargin(args.size(), 0u, 0u, "MessageDigest.getDigestLength");
                const auto &payload = requirePayloadConst(self, "MessageDigest.getDigestLength");
                keel::Allocator *mr = cctx.engine ? cctx.engine->allocator() : nullptr;
                outs[0] = Value::scalar(keel::as<keel::f64>(payload.digest.output_size()), mr);
            });

        md.methods.put(
            keel::String("clone", clsAlloc),
            [](Value &self, keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs,
               CallContext &cctx) {
                argcheck::checkNargin(args.size(), 0u, 0u, "MessageDigest.clone");
                const auto &payload = requirePayloadConst(self, "MessageDigest.clone");
                keel::Allocator *mr = cctx.engine ? cctx.engine->allocator() : nullptr;
                outs[0] = makeMessageDigestObject(payload.digest, mr);
            });

        md.methods.put(
            keel::String("toString", clsAlloc),
            [](Value &self, keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs,
               CallContext &cctx) {
                argcheck::checkNargin(args.size(), 0u, 0u, "MessageDigest.toString");
                const auto &payload = requirePayloadConst(self, "MessageDigest.toString");
                const auto text = keel::format("{} Message Digest (keel::crypto)",
                                               payload.digest.algorithm_name());
                keel::Allocator *mr = cctx.engine ? cctx.engine->allocator() : nullptr;
                outs[0] = Value::fromString(text.as_ref(), mr);
            });

        ctx.registerClass(keel::move(md));
    }

    static constexpr BuiltinEntry kJavaSecEntries[] = {
        {"java.security.MessageDigest.getInstance", &rt_messageDigestGetInstance},
        {"java.security.MessageDigest.isEqual",     &rt_messageDigestIsEqual},
    };
    ctx.registerFunctions("", keel::ArrayRef<BuiltinEntry>(kJavaSecEntries));
}

} // namespace numkit
