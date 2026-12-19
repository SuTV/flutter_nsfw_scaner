package com.example.nsfw_detect_ios.ml

import android.content.Context
import android.graphics.Bitmap
import java.io.File
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel

/**
 * Common surface for all ML inference engines. Lets the scanner swap
 * TFLite / ONNX / future runtimes without touching the call sites.
 *
 * Mirrors the `MLEngine` Swift protocol in `ios/Classes/ml/MLEngine.swift`.
 */
interface MLEngine {
    val descriptor: ModelDescriptorNative

    /** Load the model into memory. Idempotent. */
    suspend fun load()

    /** Free model resources. Safe to call multiple times. */
    fun unload()

    /**
     * Coroutine-aware unload that awaits any in-flight [load] or [classify]
     * before releasing native resources so memory is reclaimed deterministically.
     */
    suspend fun unloadSuspend() {
        unload()
    }

    /** Run inference on one bitmap. Implementations must be safe to call concurrently. */
    suspend fun classify(bitmap: Bitmap): List<NsfwLabel>

    /**
     * Run inference on a batch of bitmaps. Default implementation falls back to
     * serial [classify] calls so engines don't have to override.
     */
    suspend fun classifyBatch(bitmaps: List<Bitmap>): List<List<NsfwLabel>> {
        val results = ArrayList<List<NsfwLabel>>(bitmaps.size)
        for (bmp in bitmaps) results.add(classify(bmp))
        return results
    }

    /**
     * Hint the engine which accelerator delegate to wire up at [load] time.
     * Pass null for CPU. Engines that don't expose delegate selection treat
     * this as a no-op.
     *
     * Pendant to iOS' `setPreferredComputeUnits`.
     */
    fun setPreferredAcceleratorDelegate(delegate: String?) { /* no-op */ }

    /** Delegate string the currently loaded model was built with (null until loaded). */
    val loadedDelegate: String?
        get() = null
}

/** Errors raised by [MLEngine] implementations and the registry. */
sealed class MLEngineError(message: String) : Exception(message) {
    class ModelNotFound(val modelId: String) :
        MLEngineError("ML model not found: $modelId")

    class ModelNotDownloaded(val modelId: String) :
        MLEngineError("ML model not downloaded: $modelId. Download it first.")

    class NotLoaded :
        MLEngineError("ML model not loaded. Call load() first.")

    class BatchSizeMismatch(val expected: Int, val got: Int) :
        MLEngineError("Batch output count mismatch: expected $expected, got $got.")

    class InvalidOutput :
        MLEngineError("ML model returned invalid output.")

    class ModelCorrupt(val modelId: String, val reason: String) :
        MLEngineError(
            "ML model corrupt: $modelId — $reason. " +
                "If you are using the bundled OpenNSFW2 asset, replace " +
                "android/src/main/assets/open_nsfw2.tflite with the real " +
                "TFLite flatbuffer (see README → \"Get the model\"). For " +
                "downloaded models, delete the cached artifact and re-download."
        )

    class OutOfMemory(val modelId: String, val reason: String) :
        MLEngineError("Out of memory loading ML model $modelId: $reason")
}

/**
 * Releases native resources owned by a reflectively instantiated TFLite /
 * LiteRT delegate (`GpuDelegate`, `NnApiDelegate`). Safe on API 21+ and
 * idempotent when called with `null`. Must be invoked AFTER
 * `Interpreter.close()` so the interpreter never touches a freed C++
 * `TfLiteDelegate*`.
 */
internal fun closeTFLiteDelegateQuietly(delegate: Any?) {
    if (delegate == null) return
    try {
        if (delegate is java.io.Closeable) {
            delegate.close()
        } else {
            delegate.javaClass.methods
                .firstOrNull { it.name == "close" && it.parameterTypes.isEmpty() }
                ?.invoke(delegate)
        }
    } catch (_: Throwable) {}
}

/**
 * Computes a safe TFLite CPU thread count: capped to 2 threads on 32-bit
 * (`armeabi-v7a`) processes to conserve virtual address space (1 MB stack per
 * XNNPACK pthread), and up to 4 threads on 64-bit processes.
 */
internal fun recommendedTFLiteCpuThreads(): Int {
    if (android.os.Build.SUPPORTED_64_BIT_ABIS.isEmpty()) {
        return 2
    }
    return minOf(4, Runtime.getRuntime().availableProcessors().coerceAtLeast(1))
}

/**
 * Validates the leading FlatBuffer header of a TFLite model without requiring
 * the full file to be materialized on the Java heap.
 *
 * @throws MLEngineError.ModelCorrupt when the length or `TFL3` header is invalid.
 */
internal fun validateTFLiteHeader(
    modelId: String,
    totalLength: Long,
    header: ByteArray,
    headerLength: Int = header.size,
) {
    // 8 bytes minimum for any FlatBuffer (4-byte root-table offset + 4-byte
    // file-identifier). Real models are always at least several KB; the
    // 619-byte UTF-8 placeholder slips through a length-only check, so we
    // also enforce the magic below.
    if (totalLength < 8L || headerLength < 8) {
        throw MLEngineError.ModelCorrupt(
            modelId,
            "file is only $totalLength bytes (expected a TFLite flatbuffer)"
        )
    }
    val hasMagic = header[4] == 'T'.code.toByte() &&
        header[5] == 'F'.code.toByte() &&
        header[6] == 'L'.code.toByte() &&
        header[7] == '3'.code.toByte()
    if (!hasMagic) {
        // Hint at the placeholder case so devs don't have to hex-dump.
        val isPlaceholder = totalLength < 4096L &&
            headerLength >= 11 &&
            header.copyOfRange(0, 11).toString(Charsets.US_ASCII) == "PLACEHOLDER"
        val reason = if (isPlaceholder) {
            "file is a text placeholder, not a TFLite flatbuffer"
        } else {
            "missing TFLite 'TFL3' file-identifier at offset 4"
        }
        throw MLEngineError.ModelCorrupt(modelId, reason)
    }
}

/**
 * Validates that [bytes] looks like a TFLite FlatBuffer model.
 */
internal fun validateTFLiteBytes(modelId: String, bytes: ByteArray) {
    validateTFLiteHeader(modelId, bytes.size.toLong(), bytes)
}

/**
 * Validates and memory-maps a standalone `.tflite` file via [FileChannel.map],
 * avoiding Java heap `readBytes()` + `ByteBuffer.allocateDirect()` copies.
 */
internal fun loadMappedTFLiteFile(modelId: String, file: File): MappedByteBuffer {
    if (!file.isFile) throw MLEngineError.ModelNotFound(modelId)
    val length = file.length()
    if (length > Int.MAX_VALUE.toLong()) {
        throw MLEngineError.ModelCorrupt(modelId, "model file exceeds 2 GiB ($length bytes)")
    }
    return FileInputStream(file).use { fis ->
        val header = ByteArray(16)
        var readTotal = 0
        while (readTotal < header.size) {
            val n = fis.read(header, readTotal, header.size - readTotal)
            if (n <= 0) break
            readTotal += n
        }
        validateTFLiteHeader(modelId, length, header, readTotal)
        fis.channel.map(FileChannel.MapMode.READ_ONLY, 0L, length).apply {
            order(ByteOrder.nativeOrder())
        }
    }
}

/**
 * Validates and memory-maps a bundled uncompressed `.tflite` APK asset via
 * [AssetFileDescriptor] + [FileChannel.map].
 */
internal fun loadMappedTFLiteAsset(
    context: Context,
    modelId: String,
    assetName: String,
): MappedByteBuffer {
    return context.assets.openFd(assetName).use { afd ->
        val startOffset = afd.startOffset
        val length = afd.declaredLength
        if (length > Int.MAX_VALUE.toLong()) {
            throw MLEngineError.ModelCorrupt(modelId, "model asset exceeds 2 GiB ($length bytes)")
        }
        FileInputStream(afd.fileDescriptor).use { fis ->
            val channel = fis.channel
            val toRead = minOf(16L, maxOf(0L, length)).toInt()
            val header = ByteArray(toRead)
            val headerBuf = ByteBuffer.wrap(header)
            var totalRead = 0
            while (totalRead < toRead) {
                val n = channel.read(headerBuf, startOffset + totalRead)
                if (n <= 0) break
                totalRead += n
            }
            validateTFLiteHeader(modelId, length, header, totalRead)
            channel.map(FileChannel.MapMode.READ_ONLY, startOffset, length).apply {
                order(ByteOrder.nativeOrder())
            }
        }
    }
}
