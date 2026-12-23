package com.example.nsfw_detect_ios.ml

/**
 * Canonical model identifiers shared between Dart and native layers.
 *
 * IMPORTANT: these strings MUST match the iOS values in
 * `ios/Classes/scanner/ScanConfiguration.swift` (`enum ModelIds`).
 */
object ModelIds {
    const val OPEN_NSFW_2 = "opennsfw2_coreml"
    const val FALCONSAI = "falconsai_nsfw"
    const val ADAMCODD = "adamcodd_nsfw"

    /** Object-detection models. Registered as [MLDetectorEngine], not [MLEngine]. */
    const val NUDENET = "nudenet"
    const val NUDENET_320N = "nudenet_320n"
    const val ERAX = "erax_nsfw"

    /** Ultra-compact SOTA mobile classifiers. */
    const val MARQO = "marqo_nsfw"
    const val VIDDEXA = "viddexa_nsfw"
}
