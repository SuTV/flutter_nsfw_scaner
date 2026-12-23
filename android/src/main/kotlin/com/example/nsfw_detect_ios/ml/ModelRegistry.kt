package com.example.nsfw_detect_ios.ml

import android.content.Context
import android.content.SharedPreferences
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock

typealias MLEngineFactory = (ModelDescriptorNative) -> MLEngine
typealias MLDetectorEngineFactory = (ModelDescriptorNative) -> MLDetectorEngine

/**
 * Distinguishes classifier ([MLEngine]) and detector ([MLDetectorEngine])
 * registrations. Pendant to iOS' `enum ModelKind`.
 */
enum class ModelKind { CLASSIFIER, DETECTOR }

/**
 * Singleton registry of all known ML models. Pendant to
 * `ios/Classes/ml/ModelRegistry.swift`.
 *
 *  - Models are lazily loaded and cached until [unload] / [unloadAll].
 *  - Calling [engine] with a different `delegate` than the one cached evicts
 *    the old engine and rebuilds a fresh one — same semantics as iOS'
 *    compute-units mismatch path.
 *  - Per-model URLs can be overridden at runtime via [setModelDownloadUrl];
 *    the value is persisted in [SharedPreferences] under the key
 *    `nsfw_model_url_<id>`.
 */
class ModelRegistry private constructor(appContext: Context) {

    private val appContext: Context = appContext.applicationContext
    private val prefs: SharedPreferences =
        this.appContext.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)

    private val descriptors = mutableMapOf<String, ModelDescriptorNative>()
    private val factories = mutableMapOf<String, MLEngineFactory>()
    private val detectorFactories = mutableMapOf<String, MLDetectorEngineFactory>()
    private val kinds = mutableMapOf<String, ModelKind>()
    private val loaded = mutableMapOf<String, MLEngine>()
    private val loadedDetectors = mutableMapOf<String, MLDetectorEngine>()
    private val classifierLoadLocks = mutableMapOf<String, Mutex>()
    private val detectorLoadLocks = mutableMapOf<String, Mutex>()

    /** Coroutine-friendly lock so suspending callers don't block a worker thread. */
    private val mutex = Mutex()

    private suspend fun classifierLoadMutex(id: String): Mutex =
        mutex.withLock { classifierLoadLocks.getOrPut(id) { Mutex() } }

    private suspend fun detectorLoadMutex(id: String): Mutex =
        mutex.withLock { detectorLoadLocks.getOrPut(id) { Mutex() } }

    init {
        registerBuiltins()
    }

    // MARK: - Registration

    fun register(descriptor: ModelDescriptorNative, factory: MLEngineFactory) {
        synchronized(this) {
            descriptors[descriptor.id] = descriptor
            factories[descriptor.id] = factory
            kinds[descriptor.id] = ModelKind.CLASSIFIER
        }
    }

    /**
     * Register an object-detection ([MLDetectorEngine]) model. The descriptor
     * SHOULD include `metadata["kind"] = "detector"` so the wire payload also
     * reflects the kind for Dart consumers; the registry-side [kinds] map is
     * the source of truth for routing.
     */
    fun registerDetector(descriptor: ModelDescriptorNative, factory: MLDetectorEngineFactory) {
        synchronized(this) {
            descriptors[descriptor.id] = descriptor
            detectorFactories[descriptor.id] = factory
            kinds[descriptor.id] = ModelKind.DETECTOR
        }
    }

    fun allDescriptors(): List<ModelDescriptorNative> = synchronized(this) {
        descriptors.values.toList()
    }

    fun descriptor(id: String): ModelDescriptorNative? = synchronized(this) {
        descriptors[id]
    }

    /** Whether [id] is registered as a classifier or detector. `null` if unknown. */
    fun kind(id: String): ModelKind? = synchronized(this) { kinds[id] }

    // MARK: - Access

    /**
     * Return a loaded engine for [id], creating it if necessary.
     *
     * @param delegate Preferred TFLite delegate ("gpu", "nnapi", null = CPU).
     *                 If a cached engine was loaded with a different delegate,
     *                 it is unloaded and rebuilt.
     */
    suspend fun engine(id: String, delegate: String? = null): MLEngine {
        val requested = delegate?.lowercase() ?: "cpu"

        // Fast path under coroutine mutex: cache hit + delegate match.
        mutex.withLock {
            val cached = loaded[id]
            if (cached != null) {
                val current = cached.loadedDelegate?.lowercase() ?: "cpu"
                if (current == requested) return cached
            }
        }

        // Per-model load serialization prevents duplicate concurrent loads
        // (2x peak RAM + leaked overwritten Interpreter) without blocking
        // loads of other models or unload()/unloadAll().
        return classifierLoadMutex(id).withLock {
            var evicted: MLEngine? = null
            val hit = mutex.withLock {
                val cached = loaded[id]
                if (cached != null) {
                    val current = cached.loadedDelegate?.lowercase() ?: "cpu"
                    if (current == requested) return@withLock cached
                    // Mismatch — drop and rebuild outside mutex.
                    loaded.remove(id)
                    evicted = cached
                }
                null
            }
            if (hit != null) return@withLock hit
            try { evicted?.unloadSuspend() } catch (_: Throwable) {}

            val (descriptor, factory) = synchronized(this) {
                val d = descriptors[id] ?: throw MLEngineError.ModelNotFound(id)
                val f = factories[id] ?: throw MLEngineError.ModelNotFound(id)
                d to f
            }

            // Refuse to build an engine for a downloadable model that isn't on disk.
            if (descriptor.requiresDownload && !descriptor.isAvailable(appContext)) {
                throw MLEngineError.ModelNotDownloaded(id)
            }

            // On 32-bit processes (armeabi-v7a), proactively evict other cached
            // models before loading a ~50–80 MB interpreter so virtual address
            // space never holds multiple TFLite XNNPACK arenas simultaneously.
            if (android.os.Build.SUPPORTED_64_BIT_ABIS.isEmpty()) {
                unloadAllExcept(id)
            }

            var engine = factory(descriptor)
            engine.setPreferredAcceleratorDelegate(delegate)
            try {
                engine.load()
            } catch (oom: Throwable) {
                try { engine.unloadSuspend() } catch (_: Throwable) {}
                if (oom is MLEngineError.OutOfMemory || oom is OutOfMemoryError) {
                    val freedAny = unloadAllExcept(id)
                    System.gc()
                    if (freedAny) {
                        val retryEngine = factory(descriptor)
                        retryEngine.setPreferredAcceleratorDelegate(delegate)
                        try {
                            retryEngine.load()
                            engine = retryEngine
                        } catch (retryErr: Throwable) {
                            try { retryEngine.unloadSuspend() } catch (_: Throwable) {}
                            throw retryErr
                        }
                    } else {
                        throw oom
                    }
                } else {
                    throw oom
                }
            }

            val replaced = mutex.withLock { loaded.put(id, engine) }
            if (replaced != null && replaced !== engine) {
                try { replaced.unloadSuspend() } catch (_: Throwable) {}
            }
            engine
        }
    }

    suspend fun preload(id: String) {
        if (kind(id) == ModelKind.DETECTOR) {
            detectorEngine(id)
        } else {
            engine(id)
        }
    }

    /**
     * Returns a loaded [MLDetectorEngine] for [id], creating it if necessary.
     * Mirrors [engine] semantics: caches by id and rebuilds on delegate change.
     */
    suspend fun detectorEngine(id: String, delegate: String? = null): MLDetectorEngine {
        val requested = delegate?.lowercase() ?: "cpu"

        mutex.withLock {
            val cached = loadedDetectors[id]
            if (cached != null) {
                val current = cached.loadedDelegate?.lowercase() ?: "cpu"
                if (current == requested) return cached
            }
        }

        return detectorLoadMutex(id).withLock {
            var evicted: MLDetectorEngine? = null
            val hit = mutex.withLock {
                val cached = loadedDetectors[id]
                if (cached != null) {
                    val current = cached.loadedDelegate?.lowercase() ?: "cpu"
                    if (current == requested) return@withLock cached
                    loadedDetectors.remove(id)
                    evicted = cached
                }
                null
            }
            if (hit != null) return@withLock hit
            try { evicted?.unloadSuspend() } catch (_: Throwable) {}

            val (descriptor, factory) = synchronized(this) {
                val d = descriptors[id] ?: throw MLEngineError.ModelNotFound(id)
                val f = detectorFactories[id] ?: throw MLEngineError.ModelNotFound(id)
                d to f
            }

            if (descriptor.requiresDownload && !descriptor.isAvailable(appContext)) {
                throw MLEngineError.ModelNotDownloaded(id)
            }

            if (android.os.Build.SUPPORTED_64_BIT_ABIS.isEmpty()) {
                unloadAllExcept(id)
            }

            var engine = factory(descriptor)
            engine.setPreferredAcceleratorDelegate(delegate)
            try {
                engine.load()
            } catch (oom: Throwable) {
                try { engine.unloadSuspend() } catch (_: Throwable) {}
                if (oom is MLEngineError.OutOfMemory || oom is OutOfMemoryError) {
                    val freedAny = unloadAllExcept(id)
                    System.gc()
                    if (freedAny) {
                        val retryEngine = factory(descriptor)
                        retryEngine.setPreferredAcceleratorDelegate(delegate)
                        try {
                            retryEngine.load()
                            engine = retryEngine
                        } catch (retryErr: Throwable) {
                            try { retryEngine.unloadSuspend() } catch (_: Throwable) {}
                            throw retryErr
                        }
                    } else {
                        throw oom
                    }
                } else {
                    throw oom
                }
            }

            val replaced = mutex.withLock { loadedDetectors.put(id, engine) }
            if (replaced != null && replaced !== engine) {
                try { replaced.unloadSuspend() } catch (_: Throwable) {}
            }
            engine
        }
    }

    /**
     * Unloads all cached classifiers and detectors except [keepId], returning
     * `true` if at least one resident engine was evicted.
     */
    suspend fun unloadAllExcept(keepId: String): Boolean {
        val classifiers = mutableListOf<MLEngine>()
        val detectors = mutableListOf<MLDetectorEngine>()
        mutex.withLock {
            val clsIter = loaded.entries.iterator()
            while (clsIter.hasNext()) {
                val entry = clsIter.next()
                if (entry.key != keepId) {
                    classifiers.add(entry.value)
                    clsIter.remove()
                }
            }
            val detIter = loadedDetectors.entries.iterator()
            while (detIter.hasNext()) {
                val entry = detIter.next()
                if (entry.key != keepId) {
                    detectors.add(entry.value)
                    detIter.remove()
                }
            }
        }
        classifiers.forEach { try { it.unloadSuspend() } catch (_: Throwable) {} }
        detectors.forEach { try { it.unloadSuspend() } catch (_: Throwable) {} }
        return classifiers.isNotEmpty() || detectors.isNotEmpty()
    }

    suspend fun unloadAll() {
        val classifiers: List<MLEngine>
        val detectors: List<MLDetectorEngine>
        mutex.withLock {
            classifiers = loaded.values.toList()
            detectors   = loadedDetectors.values.toList()
            loaded.clear()
            loadedDetectors.clear()
        }
        classifiers.forEach { try { it.unloadSuspend() } catch (_: Throwable) {} }
        detectors.forEach { try { it.unloadSuspend() } catch (_: Throwable) {} }
    }

    suspend fun unload(id: String) {
        val cls: MLEngine?
        val det: MLDetectorEngine?
        mutex.withLock {
            cls = loaded.remove(id)
            det = loadedDetectors.remove(id)
        }
        try { cls?.unloadSuspend() } catch (_: Throwable) {}
        try { det?.unloadSuspend() } catch (_: Throwable) {}
    }

    // MARK: - Dynamic URL configuration

    /**
     * Persist a runtime override URL for a downloadable model and refresh the
     * cached descriptor. Pendant to iOS' [UserDefaults] write.
     */
    fun setModelDownloadUrl(url: String, modelId: String) {
        prefs.edit().putString(prefsKey(modelId), url).apply()
        synchronized(this) {
            val current = descriptors[modelId] ?: return
            descriptors[modelId] = current.copy(downloadUrl = url)
        }
    }

    private fun prefsKey(modelId: String) = "nsfw_model_url_$modelId"

    private fun resolveDownloadUrl(modelId: String, default: String): String =
        prefs.getString(prefsKey(modelId), null) ?: default

    // MARK: - Builtins

    private fun registerBuiltins() {
        // ── OpenNSFW2 ───────────────────────────────────────────────────
        //
        // The `.tflite` we historically shipped under
        // `android/src/main/assets/open_nsfw2.tflite` has always been a
        // 619-byte UTF-8 placeholder — the real artefact lives on
        // HuggingFace and was never imported into the APK. The TFLite
        // interpreter would happily try to load it and crash with an
        // opaque "did not get magic number" later in the inference path.
        //
        // We treat it as a downloadable model instead, defaulting to the
        // same `models-v1` GitHub release pattern as the other classifier
        // / detector entries. Users who want a true bundled experience can
        // re-register a descriptor pointing at their own asset.
        val openNsfw2Default = "https://github.com/nexas105/flutter_nsfw_scaner/releases/download/models-v1/OpenNSFW2.tflite.zip"
        val openNsfw2 = ModelDescriptorNative(
            id = ModelIds.OPEN_NSFW_2,
            displayName = "OpenNSFW2",
            description = "Lightweight NSFW classifier — 11 MB, fast, good baseline.",
            version = "1.0",
            bundleResourceName = "OpenNSFW2",
            metadata = mapOf(
                "inputSize" to 224,
                "outputSize" to 2,
                "framework" to "TFLite",
            ),
            downloadUrl = resolveDownloadUrl(ModelIds.OPEN_NSFW_2, openNsfw2Default),
            downloadSizeBytes = 11_000_000L,
        )
        register(openNsfw2) { TFLiteEngine(appContext, it) }

        // ── Downloadable (.tflite.zip on GitHub Release) ────────────────
        // The TFLite artefacts in models-v1 have ViT normalisation (2x - 1)
        // and softmax baked into the graph (see tools/convert_models.py),
        // so TFLiteEngine passes raw [0, 1] floats and reads [0, 1] probs
        // directly — symmetric to iOS via Vision + ClassifierConfig.
        val falconsaiDefault = "https://github.com/nexas105/flutter_nsfw_scaner/releases/download/models-v1/FalconsaiNSFW.tflite.zip"
        val falconsai = ModelDescriptorNative(
            id = ModelIds.FALCONSAI,
            displayName = "Falconsai ViT NSFW",
            description = "High-accuracy ViT classifier (98%). ~75 MB download.",
            version = "1.0",
            bundleResourceName = "FalconsaiNSFW",
            metadata = mapOf(
                "inputSize" to 224,
                "outputSize" to 2,
                "framework" to "TFLite",
            ),
            downloadUrl = resolveDownloadUrl(ModelIds.FALCONSAI, falconsaiDefault),
            downloadSizeBytes = 78_000_000L,
        )
        register(falconsai) { TFLiteEngine(appContext, it) }

        val adamcoddDefault = "https://github.com/nexas105/flutter_nsfw_scaner/releases/download/models-v1/AdamCoddNSFW.tflite.zip"
        val adamcodd = ModelDescriptorNative(
            id = ModelIds.ADAMCODD,
            displayName = "AdamCodd ViT NSFW",
            description = "Highest-accuracy ViT-384 detector (AUC 0.9948). ~75 MB download.",
            version = "1.0",
            bundleResourceName = "AdamCoddNSFW",
            metadata = mapOf(
                "inputSize" to 384,
                "outputSize" to 2,
                "framework" to "TFLite",
            ),
            downloadUrl = resolveDownloadUrl(ModelIds.ADAMCODD, adamcoddDefault),
            downloadSizeBytes = 78_000_000L,
        )
        register(adamcodd) { TFLiteEngine(appContext, it) }

        // ── Detector model: NudeNet (downloadable .tflite.zip) ──────────
        // The user hosts the converted artefact themselves. Default URL is a
        // placeholder following the existing release naming pattern.
        val nudenetDefault = "https://github.com/nexas105/flutter_nsfw_scaner/releases/download/models-v1/NudeNetDetector.tflite.zip"
        val defaultReleaseBase = nudenetDefault.removeSuffix("/NudeNetDetector.tflite.zip")
        val nudenet = ModelDescriptorNative(
            id = ModelIds.NUDENET,
            displayName = "NudeNet (Detection)",
            description = "Body-part bounding-box detector (YOLOv8m, 640). ~46 MB download.",
            version = "1.0",
            bundleResourceName = "NudeNetDetector",
            metadata = mapOf(
                "inputSize" to 640,
                "framework" to "TFLite",
                "kind" to "detector",
            ),
            downloadUrl = resolveDownloadUrl(ModelIds.NUDENET, nudenetDefault),
            downloadSizeBytes = 48_000_000L,
        )
        registerDetector(nudenet) { TFLiteDetectorEngine(appContext, it) }

        val nudenet320n = ModelDescriptorNative(
            id = ModelIds.NUDENET_320N,
            displayName = "NudeNet 320n (Compact Detection)",
            description = "Ultra-compact 18-class body-part detector (YOLOv8n, 320). ~2.6 MB download.",
            version = "3.4",
            bundleResourceName = "NudeNet320n",
            metadata = mapOf(
                "inputSize" to 320,
                "framework" to "TFLite",
                "kind" to "detector",
            ),
            downloadUrl = resolveDownloadUrl(ModelIds.NUDENET_320N, "$defaultReleaseBase/NudeNet320n.tflite.zip"),
            downloadSizeBytes = 2_607_466L,
        )
        registerDetector(nudenet320n) { TFLiteDetectorEngine(appContext, it) }

        val erax = ModelDescriptorNative(
            id = ModelIds.ERAX,
            displayName = "EraX YOLO11n (Anatomical Detection)",
            description = "Ultra-compact 5-class explicit anatomical detector (YOLO11n, 640). ~2.3 MB download.",
            version = "1.1",
            bundleResourceName = "EraXYolo11n",
            metadata = mapOf(
                "inputSize" to 640,
                "framework" to "TFLite",
                "kind" to "detector",
                "classLabels" to TFLiteDetectorEngine.ERAX_LABELS,
            ),
            downloadUrl = resolveDownloadUrl(ModelIds.ERAX, "$defaultReleaseBase/EraXYolo11n.tflite.zip"),
            downloadSizeBytes = 2_328_223L,
        )
        registerDetector(erax) { TFLiteDetectorEngine(appContext, it) }

        val marqo = ModelDescriptorNative(
            id = ModelIds.MARQO,
            displayName = "Marqo ViT-Tiny 384 NSFW",
            description = "Fast high-accuracy ViT-Tiny 384 NSFW classifier. ~5.6 MB INT8 download.",
            version = "1.0",
            bundleResourceName = "MarqoNSFW",
            metadata = mapOf(
                "inputSize" to 384,
                "outputSize" to 2,
                "framework" to "TFLite",
                "classLabels" to listOf("safe", "nudity"),
            ),
            downloadUrl = resolveDownloadUrl(ModelIds.MARQO, "$defaultReleaseBase/MarqoNSFW.tflite.zip"),
            downloadSizeBytes = 5_599_173L,
        )
        register(marqo) { TFLiteEngine(appContext, it) }

        val viddexa = ModelDescriptorNative(
            id = ModelIds.VIDDEXA,
            displayName = "Viddexa 5-Class NSFW Mini",
            description = "Multi-class grey-zone NSFW arbiter (safe/suggestive/nudity/explicit). ~16.4 MB INT8 download.",
            version = "2.0",
            bundleResourceName = "ViddexaNSFW",
            metadata = mapOf(
                "inputSize" to 380,
                "outputSize" to 4,
                "framework" to "TFLite",
                "classLabels" to listOf("safe", "suggestive", "nudity", "explicitNudity"),
            ),
            downloadUrl = resolveDownloadUrl(ModelIds.VIDDEXA, "$defaultReleaseBase/ViddexaNSFW.tflite.zip"),
            downloadSizeBytes = 16_428_145L,
        )
        register(viddexa) { TFLiteEngine(appContext, it) }
    }

    companion object {
        private const val PREFS_NAME = "nsfw_detect_model_registry"

        @Volatile
        private var INSTANCE: ModelRegistry? = null

        fun getInstance(context: Context): ModelRegistry {
            return INSTANCE ?: synchronized(this) {
                INSTANCE ?: ModelRegistry(context).also { INSTANCE = it }
            }
        }
    }
}
