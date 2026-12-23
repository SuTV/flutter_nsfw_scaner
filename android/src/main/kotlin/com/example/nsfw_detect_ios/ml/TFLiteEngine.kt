package com.example.nsfw_detect_ios.ml

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Color
import android.util.Log
import org.tensorflow.lite.Interpreter
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * Generalized TFLite inference engine. The model is selected via
 * [ModelDescriptorNative] (bundled or downloaded), input size and output
 * shape come from descriptor metadata, and category mapping is applied per
 * model id.
 *
 * Pendant to `ios/Classes/ml/CoreMLEngine.swift`.
 */
class TFLiteEngine(
    private val context: Context,
    override val descriptor: ModelDescriptorNative,
) : MLEngine {

    private var interpreter: Interpreter? = null
    private var modelBuffer: ByteBuffer? = null
    private var activeDelegate: Any? = null
    private var preferredDelegate: String? = null
    private var actualLoadedDelegate: String? = null
    private var scratchPixels: IntArray? = null
    private var scratchInputBuffer: ByteBuffer? = null

    private val nativeLock = Any()
    private var activeRuns = 0
    private var pendingUnload = false

    /** Coarse-grained lock around `Interpreter.run` — TFLite interpreters are not thread-safe. */
    private val runMutex = Mutex()
    private val loadMutex = Mutex()

    private val inputSize: Int =
        (descriptor.metadata["inputSize"] as? Number)?.toInt() ?: DEFAULT_INPUT_SIZE
    private val outputSize: Int =
        (descriptor.metadata["outputSize"] as? Number)?.toInt() ?: DEFAULT_OUTPUT_SIZE

    override val loadedDelegate: String?
        get() = synchronized(nativeLock) { actualLoadedDelegate }

    override fun setPreferredAcceleratorDelegate(delegate: String?) {
        synchronized(nativeLock) {
            if (interpreter != null && !pendingUnload && actualLoadedDelegate == delegate) return
            preferredDelegate = delegate
        }
    }

    override suspend fun load() = loadMutex.withLock {
        val prevDelegateToClose: Any? = synchronized(nativeLock) {
            if (interpreter != null && !pendingUnload) return@withLock
            if (interpreter != null && pendingUnload && activeRuns == 0) {
                val oldInterp = interpreter
                val oldDel = activeDelegate
                interpreter = null
                activeDelegate = null
                modelBuffer = null
                actualLoadedDelegate = null
                scratchPixels = null
                scratchInputBuffer = null
                pendingUnload = false
                try { oldInterp?.close() } catch (_: Throwable) {}
                oldDel
            } else {
                pendingUnload = false
                val d = activeDelegate
                activeDelegate = null
                d
            }
        }
        closeTFLiteDelegateQuietly(prevDelegateToClose)

        val buffer = try {
            loadModelBuffer()
        } catch (oom: OutOfMemoryError) {
            System.gc()
            throw MLEngineError.OutOfMemory(
                descriptor.id,
                "OutOfMemory loading model buffer: ${oom.message ?: "memory exhausted"}",
            )
        }
        val requestedPref = synchronized(nativeLock) { preferredDelegate }
        val options = Interpreter.Options().apply {
            setNumThreads(recommendedTFLiteCpuThreads())
        }
        val appliedDelegate: Any? = when (requestedPref?.lowercase()) {
            "gpu" -> {
                tryAddDelegate(
                    options,
                    listOf(
                        "org.tensorflow.lite.gpu.GpuDelegate",
                        "com.google.ai.edge.litert.gpu.GpuDelegate",
                    ),
                    "GPU",
                )
            }
            "nnapi" -> {
                tryAddDelegate(
                    options,
                    listOf(
                        "org.tensorflow.lite.nnapi.NnApiDelegate",
                        "com.google.ai.edge.litert.nnapi.NnApiDelegate",
                    ),
                    "NNAPI",
                )
            }
            else -> null
        }
        val delegateActuallyApplied = appliedDelegate != null

        val created: Interpreter
        val inShape: IntArray
        try {
            created = Interpreter(buffer, options)
            inShape = created.getInputTensor(0).shape()
        } catch (oom: OutOfMemoryError) {
            closeTFLiteDelegateQuietly(appliedDelegate)
            System.gc()
            throw MLEngineError.OutOfMemory(
                descriptor.id,
                "OutOfMemory initializing interpreter: ${oom.message ?: "memory exhausted"}",
            )
        } catch (t: Throwable) {
            closeTFLiteDelegateQuietly(appliedDelegate)
            throw t
        }
        val layout = if (inShape.size == 4 && inShape[1] == 3 && inShape[3] != 3) "NCHW" else "NHWC"
        val resolvedDelegate = when (requestedPref?.lowercase()) {
            null -> "cpu"
            else -> if (delegateActuallyApplied) requestedPref else "cpu"
        }
        var staleInterp: Interpreter? = null
        var staleDelegate: Any? = null
        synchronized(nativeLock) {
            staleInterp = interpreter
            staleDelegate = activeDelegate
            interpreter = created
            modelBuffer = buffer
            activeDelegate = appliedDelegate
            actualLoadedDelegate = resolvedDelegate
            pendingUnload = false
        }
        if (staleInterp !== null && staleInterp !== created) {
            try { staleInterp?.close() } catch (_: Throwable) {}
        }
        if (staleDelegate !== null && staleDelegate !== appliedDelegate) {
            closeTFLiteDelegateQuietly(staleDelegate)
        }
        Log.i(TAG, "Loaded model ${descriptor.id} (requested=${requestedPref ?: "cpu"}, actual=$resolvedDelegate, inputShape=${inShape.contentToString()}, layout=$layout)")
    }

    override fun unload() {
        var interpToClose: Interpreter? = null
        var delegateToClose: Any? = null
        synchronized(nativeLock) {
            if (activeRuns > 0) {
                pendingUnload = true
                return
            }
            pendingUnload = false
            interpToClose = interpreter
            delegateToClose = activeDelegate
            interpreter = null
            activeDelegate = null
            modelBuffer = null
            actualLoadedDelegate = null
            scratchPixels = null
            scratchInputBuffer = null
        }
        try {
            interpToClose?.close()
        } catch (_: Throwable) {}
        closeTFLiteDelegateQuietly(delegateToClose)
    }

    override suspend fun unloadSuspend() {
        loadMutex.withLock {
            runMutex.withLock {
                unload()
            }
        }
    }

    /** Backwards-compatible alias used by older call sites. */
    fun close() = unload()

    private fun releaseActiveRun() {
        var interpToClose: Interpreter? = null
        var delegateToClose: Any? = null
        synchronized(nativeLock) {
            activeRuns = (activeRuns - 1).coerceAtLeast(0)
            if (activeRuns == 0 && pendingUnload) {
                pendingUnload = false
                interpToClose = interpreter
                delegateToClose = activeDelegate
                interpreter = null
                activeDelegate = null
                modelBuffer = null
                actualLoadedDelegate = null
                scratchPixels = null
                scratchInputBuffer = null
            }
        }
        try {
            interpToClose?.close()
        } catch (_: Throwable) {}
        closeTFLiteDelegateQuietly(delegateToClose)
    }

    override suspend fun classify(bitmap: Bitmap): List<NsfwLabel> {
        for (attempt in 0..1) {
            val needsLoad = synchronized(nativeLock) { interpreter == null || pendingUnload }
            if (needsLoad) load()

            val labels = runMutex.withLock {
                val interp = synchronized(nativeLock) {
                    val current = if (pendingUnload) null else interpreter
                    if (current != null) activeRuns++
                    current
                } ?: return@withLock null

                try {
                    runClassifyLocked(interp, bitmap)
                } catch (oom: OutOfMemoryError) {
                    scratchPixels = null
                    scratchInputBuffer = null
                    System.gc()
                    throw MLEngineError.OutOfMemory(
                        descriptor.id,
                        "OutOfMemory running classifier: ${oom.message ?: "memory exhausted"}",
                    )
                } finally {
                    releaseActiveRun()
                }
            }
            if (labels != null) return labels
        }
        throw MLEngineError.NotLoaded()
    }

    private fun runClassifyLocked(interp: Interpreter, bitmap: Bitmap): List<NsfwLabel> {
        val inShape = interp.getInputTensor(0).shape()
        val isNchw = inShape.size == 4 && inShape[1] == 3 && inShape[3] != 3
        val targetH = if (isNchw) {
            inShape[2].takeIf { it > 0 } ?: inputSize
        } else {
            if (inShape.size == 4 && inShape[1] > 0) inShape[1] else inputSize
        }
        val targetW = if (isNchw) {
            inShape[3].takeIf { it > 0 } ?: inputSize
        } else {
            if (inShape.size == 4 && inShape[2] > 0) inShape[2] else inputSize
        }

        val resized: Bitmap
        val ownsResized: Boolean
        if (bitmap.width == targetW && bitmap.height == targetH) {
            resized = bitmap
            ownsResized = false
        } else {
            resized = Bitmap.createScaledBitmap(bitmap, targetW, targetH, true)
            ownsResized = resized !== bitmap
        }

        try {
            val pixelCount = targetW * targetH
            var pixels = scratchPixels
            if (pixels == null || pixels.size != pixelCount) {
                pixels = IntArray(pixelCount)
                scratchPixels = pixels
            }
            resized.getPixels(pixels, 0, targetW, 0, 0, targetW, targetH)

            val requiredBytes = pixelCount * 3 * 4
            var inputBuffer = scratchInputBuffer
            if (inputBuffer == null || inputBuffer.capacity() != requiredBytes) {
                inputBuffer = ByteBuffer.allocateDirect(requiredBytes).apply {
                    order(ByteOrder.nativeOrder())
                }
                scratchInputBuffer = inputBuffer
            } else {
                inputBuffer.clear()
            }
            if (isNchw) {
                for (pixel in pixels) {
                    inputBuffer.putFloat(((pixel shr 16) and 0xFF) / 255f)
                }
                for (pixel in pixels) {
                    inputBuffer.putFloat(((pixel shr 8) and 0xFF) / 255f)
                }
                for (pixel in pixels) {
                    inputBuffer.putFloat((pixel and 0xFF) / 255f)
                }
            } else {
                for (pixel in pixels) {
                    inputBuffer.putFloat(((pixel shr 16) and 0xFF) / 255f)
                    inputBuffer.putFloat(((pixel shr 8) and 0xFF) / 255f)
                    inputBuffer.putFloat((pixel and 0xFF) / 255f)
                }
            }
            inputBuffer.rewind()

            val outShape = interp.getOutputTensor(0).shape()
            val actualOutSize = if (outShape.isNotEmpty() && outShape.last() > 0) {
                outShape.last()
            } else {
                outputSize
            }
            val outputArray = Array(1) { FloatArray(actualOutSize) }
            interp.run(inputBuffer, outputArray)
            return parseOutput(outputArray[0])
        } finally {
            if (ownsResized && !resized.isRecycled) resized.recycle()
        }
    }

    // MARK: - Output parsing

    private fun normaliseProbabilitiesOrLogits(raw: FloatArray): FloatArray {
        if (raw.isEmpty()) return raw
        var allInRange = true
        var sum = 0f
        var maxVal = Float.NEGATIVE_INFINITY
        for (v in raw) {
            if (!v.isFinite() || v < -0.001f || v > 1.001f) {
                allInRange = false
            }
            if (v.isFinite()) {
                sum += v
                if (v > maxVal) maxVal = v
            }
        }
        if (allInRange && kotlin.math.abs(sum - 1f) < 0.05f) {
            return FloatArray(raw.size) { raw[it].coerceIn(0f, 1f) }
        }
        if (!maxVal.isFinite()) {
            return FloatArray(raw.size) { 1f / raw.size }
        }
        val exps = FloatArray(raw.size)
        var expSum = 0f
        for (i in raw.indices) {
            val e = if (raw[i].isFinite()) kotlin.math.exp((raw[i] - maxVal).toDouble()).toFloat() else 0f
            exps[i] = e
            expSum += e
        }
        if (expSum <= 0f || !expSum.isFinite()) {
            return FloatArray(raw.size) { 1f / raw.size }
        }
        return FloatArray(raw.size) { (exps[it] / expSum).coerceIn(0f, 1f) }
    }

    private fun canonicalCategory(rawIdentifier: String): String {
        val norm = rawIdentifier.trim().lowercase().replace('-', '_').replace(' ', '_')
        return when (norm) {
            "safe", "sfw", "normal", "neutral", "drawing", "drawings", "non_nsfw" -> "safe"
            "suggestive", "sexy", "revealing", "questionable" -> "suggestive"
            "nudity", "nude", "nsfw" -> "nudity"
            "explicit", "explicit_nudity", "explicite", "porn", "pornographic", "hentai" -> "explicitNudity"
            else -> when {
                norm.startsWith("explicit") || norm.contains("porn") || norm.contains("hentai") -> "explicitNudity"
                norm.startsWith("nude") || norm.startsWith("nsfw") || norm.startsWith("adult") -> "nudity"
                norm.startsWith("safe") || norm.startsWith("neutral") || norm.startsWith("draw") -> "safe"
                norm.startsWith("suggest") || norm.startsWith("sex") || norm.startsWith("reveal") -> "suggestive"
                else -> "unknown"
            }
        }
    }

    private fun aggregateCategories(rawNames: List<String>, probs: FloatArray): List<NsfwLabel> {
        val sums = LinkedHashMap<String, Float>()
        val count = minOf(rawNames.size, probs.size)
        for (i in 0 until count) {
            val p = probs[i]
            if (!p.isFinite()) continue
            val cat = canonicalCategory(rawNames[i])
            sums[cat] = (sums[cat] ?: 0f) + p.coerceAtLeast(0f)
        }
        return sums.entries
            .map { NsfwLabel(it.key, it.value.coerceIn(0f, 1f)) }
            .sortedByDescending { it.confidence }
    }

    private fun parseOutput(raw: FloatArray): List<NsfwLabel> {
        val n = raw.size
        if (n <= 0) return emptyList()
        val probs = normaliseProbabilitiesOrLogits(raw)

        val configuredLabels = (descriptor.metadata["classLabels"] as? List<*>)
            ?.mapNotNull { it?.toString()?.trim()?.takeIf(String::isNotEmpty) }
        if (configuredLabels != null && configuredLabels.size == n) {
            return aggregateCategories(configuredLabels, probs)
        }

        if (n == 2) {
            return listOf(
                NsfwLabel("safe", probs[0]),
                NsfwLabel("nudity", probs[1]),
            ).sortedByDescending { it.confidence }
        }

        if (n == 4) {
            return aggregateCategories(
                listOf("safe", "suggestive", "nudity", "explicitNudity"),
                probs,
            )
        }

        val safe = probs[0]
        val nsfw = if (n > 1) probs[n - 1] else (1f - safe).coerceIn(0f, 1f)
        return listOf(
            NsfwLabel("safe", safe),
            NsfwLabel("nudity", nsfw),
        ).sortedByDescending { it.confidence }
    }

    // MARK: - Asset loading

    private fun loadModelBuffer(): ByteBuffer {
        // Custom-registered model — assetPath is absolute, already validated
        // by ScanMethodHandler.registerModel (sandbox + existence + magic).
        descriptor.customAssetPath?.let { custom ->
            return loadMappedTFLiteFile(descriptor.id, File(custom))
        }

        // Downloaded model takes precedence — descriptor said it requires download.
        if (descriptor.requiresDownload) {
            val resourceName = descriptor.bundleResourceName
                ?: throw MLEngineError.ModelNotFound(descriptor.id)
            val file = ModelDownloadManager.getInstance(context).localFile(resourceName)
                ?: throw MLEngineError.ModelNotDownloaded(descriptor.id)
            val tfliteFile = resolveTFLiteFile(file)
                ?: throw MLEngineError.ModelNotFound(descriptor.id)
            return loadMappedTFLiteFile(descriptor.id, tfliteFile)
        }

        // Bundled in assets/. Asset filename derived from bundleResourceName.
        // OpenNSFW2 has been flipped to download-on-demand (the historical
        // bundled file was always a UTF-8 placeholder), so this path now
        // only fires for custom descriptors a host app registers itself.
        val resourceName = descriptor.bundleResourceName ?: descriptor.id
        val candidates = listOf("$resourceName.tflite")

        var lastError: Throwable? = null
        for (assetName in candidates) {
            try {
                return loadMappedTFLiteAsset(context, descriptor.id, assetName)
            } catch (corrupt: MLEngineError.ModelCorrupt) {
                throw corrupt
            } catch (oom: OutOfMemoryError) {
                throw oom
            } catch (t: Throwable) {
                lastError = t
            }
        }
        Log.w(TAG, "No bundled TFLite asset found for ${descriptor.id}; last error: ${lastError?.message}")
        throw MLEngineError.ModelNotFound(descriptor.id)
    }

    /** When the downloaded artifact is a directory, look for a .tflite inside. */
    private fun resolveTFLiteFile(path: File): File? {
        if (path.isFile) return path
        if (path.isDirectory) {
            return path.walkTopDown().firstOrNull { it.isFile && it.name.endsWith(".tflite") }
        }
        return null
    }

    // MARK: - Delegate reflection

    /**
     * Try every `candidates` class until one succeeds. Returns the applied
     * delegate instance (so [unload] can release its native handle), or `null`
     * if all candidates failed (caller can then mark [actualLoadedDelegate] =
     * "cpu" for transparency — #20).
     *
     * Failure path stops swallowing: every candidate failure logs at WARN
     * with the underlying exception, and a final WARN summarises the
     * fallback so users have something to grep in their logs.
     */
    private fun tryAddDelegate(
        options: Interpreter.Options,
        candidates: List<String>,
        tag: String,
    ): Any? {
        for (className in candidates) {
            var createdDelegate: Any? = null
            try {
                val delegateCls = Class.forName(className)
                val delegate = delegateCls.getDeclaredConstructor().newInstance()
                createdDelegate = delegate
                val method = options.javaClass.methods.firstOrNull {
                    it.name == "addDelegate" && it.parameterTypes.size == 1
                }
                if (method == null) {
                    closeTFLiteDelegateQuietly(delegate)
                    createdDelegate = null
                    continue
                }
                method.invoke(options, delegate)
                Log.i(TAG, "$tag delegate enabled via $className")
                return delegate
            } catch (t: Throwable) {
                closeTFLiteDelegateQuietly(createdDelegate)
                Log.w(TAG, "Falling back to CPU: $tag delegate $className unavailable — ${t.message}", t)
            }
        }
        Log.w(TAG, "Falling back to CPU: $tag delegate could not be loaded for ${descriptor.id}")
        return null
    }

    private companion object {
        const val TAG = "NSFW-TFLite"
        const val DEFAULT_INPUT_SIZE = 224
        const val DEFAULT_OUTPUT_SIZE = 2
    }
}
