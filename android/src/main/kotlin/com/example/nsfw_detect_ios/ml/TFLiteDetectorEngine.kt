package com.example.nsfw_detect_ios.ml

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Rect
import android.util.Log
import org.tensorflow.lite.Interpreter
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.abs
import kotlin.math.roundToInt

/**
 * TFLite object-detection engine for YOLOv8-style NudeNet models.
 *
 * Expected output tensor (single output, raw ultralytics YOLOv8 export):
 *   - shape `[1, 22, A]` where `22 = 4 (cx, cy, w, h in input pixels) + 18
 *     class scores in [0, 1]`, and `A` is the total anchor count across
 *     detection scales (8400 for input 640).
 *
 * Per-anchor processing: argmax class over channels 4..21, drop anchors
 * below [minConfidence], convert `(cx, cy, w, h)` → normalised
 * `(x, y, width, height)` with top-left origin, then run class-aware
 * NMS at `IOU_THRESHOLD = 0.45`. The final list mirrors the iOS path
 * via Vision's built-in NMS.
 *
 * Pendant to `ios/Classes/ml/CoreMLDetectorEngine.swift`.
 */
class TFLiteDetectorEngine(
    private val context: Context,
    override val descriptor: ModelDescriptorNative,
) : MLDetectorEngine {

    private var interpreter: Interpreter? = null
    private var modelBuffer: ByteBuffer? = null
    private var activeDelegate: Any? = null
    private var preferredDelegate: String? = null
    private var actualLoadedDelegate: String? = null
    private var scratchLetterboxBitmap: Bitmap? = null
    private var scratchPixels: IntArray? = null
    private var scratchInputBuffer: ByteBuffer? = null
    private var scratchOutput: Array<Array<FloatArray>>? = null

    private val nativeLock = Any()
    private var activeRuns = 0
    private var pendingUnload = false

    private val runMutex = Mutex()
    private val loadMutex = Mutex()

    private val inputSize: Int =
        (descriptor.metadata["inputSize"] as? Number)?.toInt() ?: DEFAULT_INPUT_SIZE

    private val classLabels: List<String> =
        (descriptor.metadata["classLabels"] as? List<*>)
            ?.mapNotNull { it?.toString()?.trim()?.uppercase()?.takeIf(String::isNotEmpty) }
            ?.takeIf { it.isNotEmpty() }
            ?: NUDENET_LABELS

    private val numClasses: Int = classLabels.size
    private val expectedChannels: Int = 4 + numClasses

    private var minConfidence: Float = 0.25f

    override val loadedDelegate: String?
        get() = synchronized(nativeLock) { actualLoadedDelegate }

    override fun setPreferredAcceleratorDelegate(delegate: String?) {
        synchronized(nativeLock) {
            if (interpreter != null && !pendingUnload && actualLoadedDelegate == delegate) return
            preferredDelegate = delegate
        }
    }

    override fun setMinConfidence(minConfidence: Float) {
        this.minConfidence = maxOf(0f, minConfidence)
    }

    override suspend fun load() = loadMutex.withLock {
        val prevDelegateToClose: Any?
        var prevBitmapToRecycle: Bitmap? = null
        synchronized(nativeLock) {
            if (interpreter != null && !pendingUnload) return@withLock
            if (interpreter != null && pendingUnload && activeRuns == 0) {
                val oldInterp = interpreter
                val oldDel = activeDelegate
                prevBitmapToRecycle = scratchLetterboxBitmap
                interpreter = null
                activeDelegate = null
                modelBuffer = null
                actualLoadedDelegate = null
                scratchLetterboxBitmap = null
                scratchPixels = null
                scratchInputBuffer = null
                scratchOutput = null
                pendingUnload = false
                try { oldInterp?.close() } catch (_: Throwable) {}
                prevDelegateToClose = oldDel
            } else {
                pendingUnload = false
                prevDelegateToClose = activeDelegate
                activeDelegate = null
            }
        }
        if (prevBitmapToRecycle != null && !prevBitmapToRecycle!!.isRecycled) {
            try { prevBitmapToRecycle!!.recycle() } catch (_: Throwable) {}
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

        val created: Interpreter = try {
            Interpreter(buffer, options)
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
        Log.i(TAG, "Loaded detector ${descriptor.id} (requested=${requestedPref ?: "cpu"}, actual=$resolvedDelegate)")
    }

    override fun unload() {
        var interpToClose: Interpreter? = null
        var delegateToClose: Any? = null
        var bitmapToRecycle: Bitmap? = null
        synchronized(nativeLock) {
            if (activeRuns > 0) {
                pendingUnload = true
                return
            }
            pendingUnload = false
            interpToClose = interpreter
            delegateToClose = activeDelegate
            bitmapToRecycle = scratchLetterboxBitmap
            interpreter = null
            activeDelegate = null
            modelBuffer = null
            actualLoadedDelegate = null
            scratchLetterboxBitmap = null
            scratchPixels = null
            scratchInputBuffer = null
            scratchOutput = null
        }
        if (bitmapToRecycle != null && !bitmapToRecycle!!.isRecycled) {
            try { bitmapToRecycle!!.recycle() } catch (_: Throwable) {}
        }
        try { interpToClose?.close() } catch (_: Throwable) {}
        closeTFLiteDelegateQuietly(delegateToClose)
    }

    override suspend fun unloadSuspend() {
        loadMutex.withLock {
            runMutex.withLock {
                unload()
            }
        }
    }

    private fun releaseActiveRun() {
        var interpToClose: Interpreter? = null
        var delegateToClose: Any? = null
        var bitmapToRecycle: Bitmap? = null
        synchronized(nativeLock) {
            activeRuns = (activeRuns - 1).coerceAtLeast(0)
            if (activeRuns == 0 && pendingUnload) {
                pendingUnload = false
                interpToClose = interpreter
                delegateToClose = activeDelegate
                bitmapToRecycle = scratchLetterboxBitmap
                interpreter = null
                activeDelegate = null
                modelBuffer = null
                actualLoadedDelegate = null
                scratchLetterboxBitmap = null
                scratchPixels = null
                scratchInputBuffer = null
                scratchOutput = null
            }
        }
        if (bitmapToRecycle != null && !bitmapToRecycle!!.isRecycled) {
            try { bitmapToRecycle!!.recycle() } catch (_: Throwable) {}
        }
        try { interpToClose?.close() } catch (_: Throwable) {}
        closeTFLiteDelegateQuietly(delegateToClose)
    }

    override suspend fun detect(bitmap: Bitmap): List<BodyPartDetection> {
        for (attempt in 0..1) {
            val needsLoad = synchronized(nativeLock) { interpreter == null || pendingUnload }
            if (needsLoad) load()

            val detections = runMutex.withLock {
                val interp = synchronized(nativeLock) {
                    val current = if (pendingUnload) null else interpreter
                    if (current != null) activeRuns++
                    current
                } ?: return@withLock null

                try {
                    runDetectLocked(interp, bitmap)
                } catch (oom: OutOfMemoryError) {
                    val oldBmp = scratchLetterboxBitmap
                    scratchLetterboxBitmap = null
                    scratchPixels = null
                    scratchInputBuffer = null
                    scratchOutput = null
                    if (oldBmp != null && !oldBmp.isRecycled) {
                        try { oldBmp.recycle() } catch (_: Throwable) {}
                    }
                    System.gc()
                    throw MLEngineError.OutOfMemory(
                        descriptor.id,
                        "OutOfMemory running detector: ${oom.message ?: "memory exhausted"}",
                    )
                } finally {
                    releaseActiveRun()
                }
            }
            if (detections != null) return detections
        }
        throw MLEngineError.NotLoaded()
    }

    private fun runDetectLocked(interp: Interpreter, bitmap: Bitmap): List<BodyPartDetection> {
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

        // Ultralytics YOLOv8 letterbox: preserve aspect ratio on neutral grey (114, 114, 114).
        val srcW = bitmap.width.coerceAtLeast(1)
        val srcH = bitmap.height.coerceAtLeast(1)
        val scale = minOf(targetW.toFloat() / srcW, targetH.toFloat() / srcH)
        val scaledW = (srcW * scale).roundToInt().coerceIn(1, targetW)
        val scaledH = (srcH * scale).roundToInt().coerceIn(1, targetH)
        val padX = (targetW - scaledW) / 2
        val padY = (targetH - scaledH) / 2

        var letterboxed = scratchLetterboxBitmap
        if (letterboxed == null ||
            letterboxed.isRecycled ||
            letterboxed.width != targetW ||
            letterboxed.height != targetH
        ) {
            if (letterboxed != null && !letterboxed.isRecycled) {
                try { letterboxed.recycle() } catch (_: Throwable) {}
            }
            letterboxed = Bitmap.createBitmap(targetW, targetH, Bitmap.Config.ARGB_8888)
            scratchLetterboxBitmap = letterboxed
        }

        val canvas = Canvas(letterboxed)
        canvas.drawColor(Color.rgb(114, 114, 114))
        val paint = Paint(Paint.FILTER_BITMAP_FLAG)
        canvas.drawBitmap(bitmap, null, Rect(padX, padY, padX + scaledW, padY + scaledH), paint)

        val pixelCount = targetW * targetH
        var pixels = scratchPixels
        if (pixels == null || pixels.size != pixelCount) {
            pixels = IntArray(pixelCount)
            scratchPixels = pixels
        }
        letterboxed.getPixels(pixels, 0, targetW, 0, 0, targetW, targetH)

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
        require(outShape.size == 3) {
            "Unexpected detector output shape ${outShape.contentToString()}; expected 3D tensor"
        }

        val dim1 = outShape[1]
        val dim2 = outShape[2]
        if (dim2 == 6 && dim1 in 1..300 && expectedChannels != 6) {
            var nmsOut = scratchOutput
            if (nmsOut == null ||
                nmsOut.isEmpty() ||
                nmsOut[0].size != dim1 ||
                nmsOut[0][0].size != 6
            ) {
                nmsOut = Array(1) { Array(dim1) { FloatArray(6) } }
                scratchOutput = nmsOut
            }
            interp.run(inputBuffer, nmsOut)
            return parseEmbeddedNms(nmsOut[0], targetW, targetH, padX, padY, scaledW, scaledH)
        }

        val channelsFirst = when {
            dim1 == expectedChannels && dim2 != expectedChannels -> true
            dim2 == expectedChannels && dim1 != expectedChannels -> false
            else -> throw IllegalArgumentException(
                "Unexpected detector output shape ${outShape.contentToString()}; expected [1, $expectedChannels, A] or [1, A, $expectedChannels]",
            )
        }
        var output = scratchOutput
        if (output == null ||
            output.isEmpty() ||
            output[0].size != dim1 ||
            output[0][0].size != dim2
        ) {
            output = Array(1) { Array(dim1) { FloatArray(dim2) } }
            scratchOutput = output
        }
        interp.run(inputBuffer, output)
        val numAnchors = if (channelsFirst) dim2 else dim1
        return parseAndNms(
            output[0],
            numAnchors,
            channelsFirst,
            targetW,
            targetH,
            padX,
            padY,
            scaledW,
            scaledH,
        )
    }

    private fun parseEmbeddedNms(
        rows: Array<FloatArray>,
        targetW: Int,
        targetH: Int,
        padX: Int,
        padY: Int,
        scaledW: Int,
        scaledH: Int,
    ): List<BodyPartDetection> {
        var maxCoord = 0f
        for (r in rows) {
            val score = r[4]
            if (!score.isFinite() || score < minConfidence) continue
            if (!r[0].isFinite() || !r[1].isFinite() || !r[2].isFinite() || !r[3].isFinite()) continue
            maxCoord = maxOf(maxCoord, abs(r[0]), abs(r[1]), abs(r[2]), abs(r[3]))
        }
        val norm = maxCoord <= 2.0f
        val results = ArrayList<BodyPartDetection>()
        for (r in rows) {
            val score = r[4]
            val rawCls = r[5]
            if (!score.isFinite() || !rawCls.isFinite() || score < minConfidence) continue
            if (!r[0].isFinite() || !r[1].isFinite() || !r[2].isFinite() || !r[3].isFinite()) continue
            val clsIdx = rawCls.roundToInt()
            val label = classLabels.getOrNull(clsIdx) ?: continue
            val x0Px = if (norm) r[0] * targetW else r[0]
            val y0Px = if (norm) r[1] * targetH else r[1]
            val x1Px = if (norm) r[2] * targetW else r[2]
            val y1Px = if (norm) r[3] * targetH else r[3]
            val xMin = ((x0Px - padX) / scaledW).coerceIn(0f, 1f)
            val yMin = ((y0Px - padY) / scaledH).coerceIn(0f, 1f)
            val xMax = ((x1Px - padX) / scaledW).coerceIn(0f, 1f)
            val yMax = ((y1Px - padY) / scaledH).coerceIn(0f, 1f)
            if (xMax <= xMin || yMax <= yMin) continue
            results.add(
                BodyPartDetection(
                    label = label,
                    confidence = score,
                    x = xMin,
                    y = yMin,
                    width = (xMax - xMin).coerceAtLeast(0f),
                    height = (yMax - yMin).coerceAtLeast(0f),
                    aggregatedCategory = BodyPartDetection.aggregateCategoryFor(label),
                ),
            )
        }
        if (results.size > 1) {
            results.sortByDescending { it.confidence }
        }
        return if (results.size > MAX_DETECTIONS) {
            results.subList(0, MAX_DETECTIONS).toList()
        } else {
            results
        }
    }

    /**
     * Parse YOLOv8 / YOLO11 raw output, invert letterbox padding back into source `[0, 1]`
     * coordinates, and apply class-aware NMS. Handles both normalized `[0, 1]`
     * and pixel-space TFLite exports cleanly.
     */
    private fun parseAndNms(
        out: Array<FloatArray>,
        numAnchors: Int,
        channelsFirst: Boolean,
        targetW: Int,
        targetH: Int,
        padX: Int,
        padY: Int,
        scaledW: Int,
        scaledH: Int,
    ): List<BodyPartDetection> {
        val rawCandidates = ArrayList<RawBox>(64)
        var maxCoord = 0f
        for (i in 0 until numAnchors) {
            var bestScore = 0f
            var bestClass = -1
            if (channelsFirst) {
                for (c in 0 until numClasses) {
                    val s = out[4 + c][i]
                    if (s.isFinite() && s > bestScore) {
                        bestScore = s
                        bestClass = c
                    }
                }
            } else {
                val anchorRow = out[i]
                for (c in 0 until numClasses) {
                    val s = anchorRow[4 + c]
                    if (s.isFinite() && s > bestScore) {
                        bestScore = s
                        bestClass = c
                    }
                }
            }
            if (bestClass < 0 || !bestScore.isFinite() || bestScore < minConfidence) continue

            val cx: Float
            val cy: Float
            val w: Float
            val h: Float
            if (channelsFirst) {
                cx = out[0][i]
                cy = out[1][i]
                w = out[2][i]
                h = out[3][i]
            } else {
                val anchorRow = out[i]
                cx = anchorRow[0]
                cy = anchorRow[1]
                w = anchorRow[2]
                h = anchorRow[3]
            }
            if (!cx.isFinite() || !cy.isFinite() || !w.isFinite() || !h.isFinite()) continue
            maxCoord = maxOf(maxCoord, abs(cx), abs(cy), abs(w), abs(h))
            rawCandidates.add(RawBox(cx, cy, w, h, bestScore, bestClass))
        }
        if (rawCandidates.isEmpty()) return emptyList()

        val coordsNormalized = maxCoord <= 2.0f
        val candidates = ArrayList<Box>(rawCandidates.size)
        for (raw in rawCandidates) {
            val cxPx = if (coordsNormalized) raw.cx * targetW else raw.cx
            val cyPx = if (coordsNormalized) raw.cy * targetH else raw.cy
            val wPx = if (coordsNormalized) raw.w * targetW else raw.w
            val hPx = if (coordsNormalized) raw.h * targetH else raw.h

            val xMin = (((cxPx - wPx * 0.5f) - padX) / scaledW).coerceIn(0f, 1f)
            val yMin = (((cyPx - hPx * 0.5f) - padY) / scaledH).coerceIn(0f, 1f)
            val xMax = (((cxPx + wPx * 0.5f) - padX) / scaledW).coerceIn(0f, 1f)
            val yMax = (((cyPx + hPx * 0.5f) - padY) / scaledH).coerceIn(0f, 1f)
            if (xMax <= xMin || yMax <= yMin) continue
            candidates.add(Box(xMin, yMin, xMax, yMax, raw.score, raw.classIndex))
        }
        if (candidates.isEmpty()) return emptyList()

        // Class-aware NMS — sort by score desc, suppress overlaps within same class.
        candidates.sortByDescending { it.score }
        val kept = ArrayList<Box>(candidates.size)
        outer@ for (cand in candidates) {
            for (k in kept) {
                if (k.classIndex != cand.classIndex) continue
                if (iou(cand, k) > IOU_THRESHOLD) continue@outer
            }
            kept.add(cand)
            if (kept.size >= MAX_DETECTIONS) break
        }

        val results = ArrayList<BodyPartDetection>(kept.size)
        for (b in kept) {
            val label = classLabels.getOrNull(b.classIndex) ?: continue
            results.add(
                BodyPartDetection(
                    label = label,
                    confidence = b.score,
                    x = b.xMin,
                    y = b.yMin,
                    width  = (b.xMax - b.xMin).coerceAtLeast(0f),
                    height = (b.yMax - b.yMin).coerceAtLeast(0f),
                    aggregatedCategory = BodyPartDetection.aggregateCategoryFor(label),
                )
            )
        }
        return results
    }

    private fun iou(a: Box, b: Box): Float {
        val interLeft   = maxOf(a.xMin, b.xMin)
        val interTop    = maxOf(a.yMin, b.yMin)
        val interRight  = minOf(a.xMax, b.xMax)
        val interBottom = minOf(a.yMax, b.yMax)
        val interW = (interRight - interLeft).coerceAtLeast(0f)
        val interH = (interBottom - interTop).coerceAtLeast(0f)
        val inter  = interW * interH
        if (inter <= 0f) return 0f
        val areaA = (a.xMax - a.xMin) * (a.yMax - a.yMin)
        val areaB = (b.xMax - b.xMin) * (b.yMax - b.yMin)
        val union = areaA + areaB - inter
        return if (union > 0f) inter / union else 0f
    }

    // MARK: - Asset loading (mirrors TFLiteEngine.loadModelBuffer)

    private fun loadModelBuffer(): ByteBuffer {
        // Custom-registered detector — bypass the bundle / download search
        // and read directly from the sandbox-validated absolute path.
        descriptor.customAssetPath?.let { custom ->
            return loadMappedTFLiteFile(descriptor.id, File(custom))
        }

        if (descriptor.requiresDownload) {
            val resourceName = descriptor.bundleResourceName
                ?: throw MLEngineError.ModelNotFound(descriptor.id)
            val file = ModelDownloadManager.getInstance(context).localFile(resourceName)
                ?: throw MLEngineError.ModelNotDownloaded(descriptor.id)
            val tfliteFile = resolveTFLiteFile(file)
                ?: throw MLEngineError.ModelNotFound(descriptor.id)
            return loadMappedTFLiteFile(descriptor.id, tfliteFile)
        }

        val resourceName = descriptor.bundleResourceName ?: descriptor.id
        return try {
            loadMappedTFLiteAsset(context, descriptor.id, "$resourceName.tflite")
        } catch (corrupt: MLEngineError.ModelCorrupt) {
            throw corrupt
        } catch (oom: OutOfMemoryError) {
            throw oom
        } catch (_: Throwable) {
            throw MLEngineError.ModelNotFound(descriptor.id)
        }
    }

    private fun resolveTFLiteFile(path: File): File? {
        if (path.isFile) return path
        if (path.isDirectory) {
            return path.walkTopDown().firstOrNull { it.isFile && it.name.endsWith(".tflite") }
        }
        return null
    }

    /**
     * Try every `candidates` class until one succeeds. Returns the applied
     * delegate instance (so [unload] can release its native handle), or `null`
     * if all candidates failed (caller can then mark [actualLoadedDelegate] =
     * "cpu" for transparency — #20).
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

    private data class RawBox(
        val cx: Float, val cy: Float, val w: Float, val h: Float,
        val score: Float, val classIndex: Int,
    )

    /** Internal representation during NMS — normalised top-left coords. */
    private data class Box(
        val xMin: Float, val yMin: Float, val xMax: Float, val yMax: Float,
        val score: Float, val classIndex: Int,
    )

    companion object {
        private const val TAG = "NSFW-TFLiteDetector"
        private const val DEFAULT_INPUT_SIZE = 640
        private const val IOU_THRESHOLD = 0.45f
        private const val MAX_DETECTIONS = 100

        /**
         * Canonical NudeNet 18-class label table (both 640m and 320n).
         */
        val NUDENET_LABELS = listOf(
            "FEMALE_GENITALIA_COVERED",
            "FACE_FEMALE",
            "BUTTOCKS_EXPOSED",
            "FEMALE_BREAST_EXPOSED",
            "FEMALE_GENITALIA_EXPOSED",
            "MALE_BREAST_EXPOSED",
            "ANUS_EXPOSED",
            "FEET_EXPOSED",
            "BELLY_COVERED",
            "FEET_COVERED",
            "ARMPITS_COVERED",
            "ARMPITS_EXPOSED",
            "FACE_MALE",
            "BELLY_EXPOSED",
            "MALE_GENITALIA_EXPOSED",
            "ANUS_COVERED",
            "FEMALE_BREAST_COVERED",
            "BUTTOCKS_COVERED",
        )

        /**
         * Canonical EraX-Anti-NSFW-V1.1 YOLO11n 5-class label table.
         */
        val ERAX_LABELS = listOf(
            "ANUS",
            "MAKE_LOVE",
            "NIPPLE",
            "PENIS",
            "VAGINA",
        )
    }
}
