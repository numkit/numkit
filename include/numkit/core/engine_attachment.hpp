/// @file engine_attachment.hpp
/// @brief Lifecycle, reflection, and reactive-checkpoint extension seam for Engine subsystems.
#pragma once

#include <keel/core.h>
#include <keel/ref.h>
#include <keel/smart_ptr.h>
#include <numkit/value/value.hpp>

namespace numkit {

class EngineAttachmentSnapshot {
public:
    virtual ~EngineAttachmentSnapshot() = default;
};

class EngineAttachment {
public:
    virtual ~EngineAttachment() = default;

    /// Invoked on `clear all` (outside functions).
    virtual void onClearAll() {}

    /// Capture state before/after reactive statement evaluation.
    virtual keel::UniquePtr<EngineAttachmentSnapshot> checkpoint() const { return nullptr; }

    /// Restore state captured by `checkpoint()`.
    virtual void restore(const EngineAttachmentSnapshot &snapshot) { (void)snapshot; }

    /// Return true if `obj` is owned by this attachment and exposes `propName`.
    virtual bool hasObjectProperty(const Value &obj, keel::StringRef propName,
                                   bool &handledOut) const
    {
        (void)obj;
        (void)propName;
        handledOut = false;
        return false;
    }

    /// Delete handles inside `obj` if owned by this attachment; return true if handled.
    virtual bool deleteObjectHandles(const Value &obj)
    {
        (void)obj;
        return false;
    }
};

} // namespace numkit
