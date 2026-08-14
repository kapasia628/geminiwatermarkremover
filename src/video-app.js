import {
    DEFAULT_ADAPTIVE_ALPHA,
    DEFAULT_ALPHA_GAIN,
    DEFAULT_DENOISE_BACKEND,
    DEFAULT_EDGE_DENOISE_STRENGTH,
    DEFAULT_HIGH_QUALITY_CLEANUP,
    DEFAULT_RESIDUAL_CLEANUP_STRENGTH,
    DEFAULT_SAMPLE_COUNT,
    DEFAULT_VIDEO_BITRATE,
    VIDEO_DENOISE_BACKENDS,
    detectGeminiVideoWatermark,
    inspectGeminiVideoFile,
    removeGeminiVideoWatermark
} from './video/videoExport.js';
import { isReferenceGeminiVideoSize } from './video/videoWatermarkCatalog.js';
import {
    getAutomaticVideoPresetConfig,
    getRelocatedReviewPresetConfig
} from './video/videoPresetPolicy.js';
import { resolveAllenkFdncnnRuntimeProfile } from './video/videoDenoiseRuntimePolicy.js';
import {
    applyVideoAdaptiveAlphaDebugOverride,
    applyVideoBitrateDebugOverride
} from './video/videoDebugControlOverrides.js';
import {
    consumeDebugFileHandoff,
    getDebugFileKind,
    pickDebugUploadFile,
    saveDebugFileHandoff
} from './shared/debugFileHandoff.js';
import { createAllenkFdncnnOnnxRuntime } from './core/allenkFdncnnOnnxRuntime.js';

if (typeof window !== 'undefined') {
    window.removeGeminiVideoWatermark = removeGeminiVideoWatermark;
    window.detectGeminiVideoWatermark = detectGeminiVideoWatermark;
    window.inspectGeminiVideoFile = inspectGeminiVideoFile;
}

const $ = (id) => document.getElementById(id);
const ALLENK_FDNCNN_WASM_PATHS = Object.freeze({
    mjs: './onnxruntime/ort-wasm-simd-threaded.js',
    wasm: './onnxruntime/ort-wasm-simd-threaded.wasm'
});
const ALLENK_FDNCNN_WEBGPU_WASM_PATHS = Object.freeze({
    mjs: './onnxruntime/ort-wasm-simd-threaded.asyncify.mjs',
    wasm: './onnxruntime/ort-wasm-simd-threaded.asyncify.wasm'
});

const state = {
    file: null,
    originalUrl: null,
    processedUrl: null,
    metadata: null,
    detection: null,
    running: false,
    jobId: 0,
    syncingPlayback: false
};

const allenkFdncnnRuntimePromises = new Map();

const els = {
    dropzone: $('dropzone'),
    fileInput: $('fileInput'),
    comparePlayer: $('comparePlayer') || document.querySelector('.compare-player'),
    afterBadge: $('afterBadge'),
    playPauseBtn: $('playPauseBtn') || $('playToggle'),
    scrubber: $('scrubber') || $('timeline'),
    timeLabel: $('timeLabel') || $('time'),
    originalVideo: $('originalVideo') || $('sourceVideo'),
    processedVideo: $('processedVideo'),
    originalEmpty: $('originalEmpty') || $('sourceEmpty'),
    processedEmpty: $('processedEmpty'),
    metadata: $('metadata'),
    detection: $('detection'),
    progressBar: $('progressBar'),
    progressText: $('progressText') || $('processState'),
    status: $('status') || $('statusMessage'),
    alphaGain: $('alphaGain'),
    alphaGainValue: $('alphaGainValue'),
    adaptiveAlpha: $('adaptiveAlpha'),
    highQualityCleanup: $('highQualityCleanup'),
    denoiseBackend: $('denoiseBackend'),
    edgeDenoiseStrength: $('edgeDenoiseStrength'),
    edgeDenoiseStrengthValue: $('edgeDenoiseStrengthValue'),
    residualCleanup: $('residualCleanup'),
    residualCleanupValue: $('residualCleanupValue'),
    videoBitrateMbps: $('videoBitrateMbps'),
    sampleCount: $('sampleCount'),
    allowLowConfidence: $('allowLowConfidence'),
    autoPresetSummary: $('autoPresetSummary'),
    processBtn: $('processBtn') || $('exportBtn'),
    detectBtn: $('detectBtn'),
    downloadBtn: $('downloadBtn'),
    resetBtn: $('resetBtn'),
    relocatedReviewPresetBtn: $('relocatedReviewPresetBtn')
};

function setStatus(message, tone = 'info') {
    if (!els.status) return;
    els.status.textContent = message || '';
    els.status.dataset.tone = tone;
}

function isLikelyJavascriptMime(contentType) {
    const mime = String(contentType || '').split(';')[0].trim().toLowerCase();
    return mime === 'application/javascript'
        || mime === 'text/javascript'
        || mime === 'application/ecmascript'
        || mime === 'text/ecmascript'
        || mime.endsWith('+javascript');
}

async function preflightWebGpuRuntimeAssets(paths) {
    try {
        const response = await fetch(paths.mjs, { cache: 'no-store' });
        if (!response.ok) {
            return {
                ok: false,
                reason: `WebGPU runtime module unavailable: ${response.status}`
            };
        }
        const contentType = response.headers.get('content-type') || '';
        if (!isLikelyJavascriptMime(contentType)) {
            return {
                ok: false,
                reason: `WebGPU runtime module is served as ${contentType || 'unknown MIME'}`
            };
        }
        return { ok: true };
    } catch (error) {
        return {
            ok: false,
            reason: error?.message || String(error)
        };
    }
}

async function loadAllenkFdncnnRuntime(runtimeProfile = resolveAllenkFdncnnRuntimeProfile()) {
    const profile = runtimeProfile || resolveAllenkFdncnnRuntimeProfile();
    if (!allenkFdncnnRuntimePromises.has(profile.id)) {
        const runtimePromise = (async () => {
            const response = await fetch(profile.modelUrl);
            if (!response.ok) {
                throw new Error(`Failed to load AI Model: ${response.status}`);
            }
            const modelBytes = new Uint8Array(await response.arrayBuffer());
            if (navigator.gpu && window.__gwrDisableWebGpuDenoise !== true) {
                try {
                    const preflight = await preflightWebGpuRuntimeAssets(ALLENK_FDNCNN_WEBGPU_WASM_PATHS);
                    if (!preflight.ok) {
                        console.warn('WebGPU AI runtime skipped:', preflight.reason);
                        throw new Error(preflight.reason);
                    }
                    setStatus('Enabling WebGPU AI Watermark Eraser...');
                    const webgpuOrt = await import('onnxruntime-web/webgpu');
                    return await createAllenkFdncnnOnnxRuntime({
                        ort: webgpuOrt,
                        modelBytes,
                        executionProvider: 'webgpu',
                        wasmPaths: ALLENK_FDNCNN_WEBGPU_WASM_PATHS,
                        inputName: 'fdncnn_input',
                        outputName: 'fdncnn_output',
                        inputShape: profile.inputShape,
                        outputShape: profile.outputShape
                    });
                } catch (error) {
                    console.warn('WebGPU AI runtime fallback to WebAssembly:', error);
                }
            }

            setStatus('Enabling WebAssembly AI Watermark Eraser...');
            const wasmOrt = await import('onnxruntime-web');
            return await createAllenkFdncnnOnnxRuntime({
                ort: wasmOrt,
                modelBytes,
                executionProvider: 'wasm',
                wasmPaths: ALLENK_FDNCNN_WASM_PATHS,
                inputName: 'fdncnn_input',
                outputName: 'fdncnn_output',
                inputShape: profile.inputShape,
                outputShape: profile.outputShape
            });
        })();

        allenkFdncnnRuntimePromises.set(profile.id, runtimePromise);
    }

    try {
        return await allenkFdncnnRuntimePromises.get(profile.id);
    } catch (error) {
        allenkFdncnnRuntimePromises.delete(profile.id);
        throw error;
    }
}

async function resolveExportDenoiseRuntime(denoiseBackend, runtimeProfile) {
    if (denoiseBackend !== VIDEO_DENOISE_BACKENDS.ALLENK_FDNCNN_BROWSER_SPIKE) {
        return null;
    }
    return await loadAllenkFdncnnRuntime(runtimeProfile);
}

function getAllenkFdncnnTemporalReuseConfig(runtime) {
    if (!runtime) return null;
    const crossOriginIsolated = Boolean(window.crossOriginIsolated);
    if (!crossOriginIsolated && window.__gwrEnableNonIsolatedThreadedWasm !== true) {
        return null;
    }
    const hasThreadedWasm = Boolean(crossOriginIsolated && typeof SharedArrayBuffer !== 'undefined');
    return {
        maxFrames: hasThreadedWasm ? 1 : 2,
        threshold: hasThreadedWasm ? 4.5 : 6.5
    };
}

function resolveDetectionAllenkFdncnnSigma(detection) {
    if (Number.isFinite(window.__gwrVideoOverrideAllenkFdncnnSigma)) {
        return Math.max(0, Math.min(150, window.__gwrVideoOverrideAllenkFdncnnSigma));
    }
    if (detection?.watermarkKind === 'veo-text') {
        return detection.template?.cleanup?.runtimeFdncnnSigma ?? 75;
    }
    return 75;
}

function resolveDetectionAllenkFdncnnPadding(detection, runtimeProfile) {
    if (Number.isFinite(window.__gwrVideoOverrideAllenkFdncnnPadding)) {
        return Math.max(0, Math.round(window.__gwrVideoOverrideAllenkFdncnnPadding));
    }
    if (detection?.watermarkKind === 'veo-text' && Number.isFinite(detection.template?.cleanup?.allenkFdncnnPadding)) {
        return detection.template.cleanup.allenkFdncnnPadding;
    }
    return runtimeProfile.padding;
}

function setProgress(progress, label) {
    const pct = Number.isFinite(progress) ? Math.max(0, Math.min(100, Math.round(progress * 100))) : 0;
    if (els.progressBar) els.progressBar.style.width = `${pct}%`;
    if (els.progressText) els.progressText.textContent = label || `${pct}%`;
}

function yieldToBrowserFrame() {
    return new Promise((resolve) => {
        const finish = () => setTimeout(resolve, 0);
        if (typeof requestAnimationFrame === 'function') {
            requestAnimationFrame(finish);
        } else {
            finish();
        }
    });
}

function createDetectionProgressHandler(jobId, { start = 0, span = 1 } = {}) {
    return ({ progress = 0, step = 'detect', sampledFrames = 0, sampleCount = 0 } = {}) => {
        if (jobId !== state.jobId) return;
        const safeProgress = Number.isFinite(progress) ? Math.max(0, Math.min(1, progress)) : 0;
        const labelByStep = {
            metadata: 'Reading Video',
            sample: sampleCount > 0 ? `Sampling Frames ${sampledFrames}/${sampleCount}` : 'Sampling Frames',
            score: 'Matching Watermark',
            done: 'Detection Complete'
        };
        setProgress(start + safeProgress * span, labelByStep[step] || 'Detecting...');
        if (step === 'sample') {
            setStatus(sampleCount > 0
                ? `Sampling video frames: ${sampledFrames}/${sampleCount}`
                : 'Sampling video frames...');
        } else if (step === 'score') {
            setStatus('Matching watermark candidates...');
        }
    };
}

function formatSeconds(value) {
    if (!Number.isFinite(value)) return 'Unknown';
    return `${value.toFixed(2)}s`;
}

function formatBitrate(value) {
    if (!Number.isFinite(value)) return 'Unknown';
    return `${(value / 1000 / 1000).toFixed(2)} Mbps`;
}

function formatPlaybackTime(value) {
    if (!Number.isFinite(value) || value < 0) return '0:00';
    const totalSeconds = Math.floor(value);
    const minutes = Math.floor(totalSeconds / 60);
    const seconds = totalSeconds % 60;
    return `${minutes}:${String(seconds).padStart(2, '0')}`;
}

function updateButtons() {
    const hasFile = Boolean(state.file);
    if (els.detectBtn) els.detectBtn.disabled = !hasFile || state.running;
    if (els.processBtn) els.processBtn.disabled = !hasFile || state.running;
    const canDownload = Boolean(state.processedUrl) && !state.running;
    if (els.downloadBtn) {
        els.downloadBtn.style.display = canDownload ? 'flex' : 'none';
        els.downloadBtn.setAttribute('aria-disabled', canDownload ? 'false' : 'true');
        els.downloadBtn.tabIndex = canDownload ? 0 : -1;
    }
    if (els.resetBtn) els.resetBtn.disabled = state.running;
    updatePlaybackControls();
}

function hasPlayableOriginal() {
    return Boolean(state.originalUrl) && Number.isFinite(els.originalVideo?.duration);
}

function hasPlayableProcessed() {
    return Boolean(state.processedUrl) && Number.isFinite(els.processedVideo?.duration);
}

function syncProcessedToOriginal({ force = false } = {}) {
    if (!hasPlayableOriginal() || !hasPlayableProcessed()) return;
    const originalTime = els.originalVideo.currentTime;
    const processedTime = els.processedVideo.currentTime;
    const delta = Math.abs(originalTime - processedTime);

    if (force || delta > 0.08) {
        state.syncingPlayback = true;
        try {
            els.processedVideo.currentTime = originalTime;
        } finally {
            state.syncingPlayback = false;
        }
    }
}

function updatePlaybackControls() {
    const playable = hasPlayableOriginal();
    if (els.playPauseBtn) {
        els.playPauseBtn.disabled = !playable;
        els.playPauseBtn.dataset.playing = Boolean(playable && !els.originalVideo.paused);
    }
    if (els.scrubber) els.scrubber.disabled = !playable;

    const currentTime = playable ? els.originalVideo.currentTime : 0;
    const duration = playable ? els.originalVideo.duration : 0;

    if (els.timeLabel) els.timeLabel.textContent = `${formatPlaybackTime(currentTime)} / ${formatPlaybackTime(duration)}`;

    if (els.scrubber && Number.isFinite(duration) && duration > 0) {
        els.scrubber.value = String(Math.round((currentTime / duration) * 1000));
    } else if (els.scrubber) {
        els.scrubber.value = '0';
    }
}

function updateCompareMode() {
    const hasProcessed = hasPlayableProcessed();
    if (els.afterBadge) els.afterBadge.hidden = !hasProcessed;
    if (els.processedEmpty) els.processedEmpty.hidden = hasProcessed;
    if (els.comparePlayer) els.comparePlayer.dataset.mode = hasProcessed ? 'split' : 'single';
}

async function playComparison() {
    if (!hasPlayableOriginal()) return;
    try {
        syncProcessedToOriginal({ force: true });
        const playPromises = [els.originalVideo.play()];
        if (hasPlayableProcessed()) {
            playPromises.push(els.processedVideo.play());
        }
        await Promise.all(playPromises);
    } catch (error) {
        console.warn('original video play failed:', error);
        setStatus('Playback paused by browser. Click Play again.', 'warn');
    } finally {
        updatePlaybackControls();
    }
}

function pauseComparison() {
    if (els.originalVideo) els.originalVideo.pause();
    if (els.processedVideo) els.processedVideo.pause();
    updatePlaybackControls();
}

function togglePlayback() {
    if (els.originalVideo.paused) {
        playComparison();
    } else {
        pauseComparison();
    }
}

function seekComparison(value) {
    const duration = Number(els.originalVideo.duration);
    if (!Number.isFinite(duration) || duration <= 0) return;
    const currentTime = (Number(value) / 1000) * duration;
    els.originalVideo.currentTime = currentTime;
    syncProcessedToOriginal({ force: true });
    updatePlaybackControls();
}

function renderAutoPresetSummary(preset = null) {
    if (!els.autoPresetSummary) return;
    if (!preset) {
        els.autoPresetSummary.innerHTML = `
            <strong class="text-slate-900 font-bold text-sm block mb-1">AI Watermark Cleaner</strong>
            <span class="text-slate-500 text-xs leading-relaxed block">Detects Gemini video watermarks and cleans them using WebCodecs & local AI.</span>
        `;
        return;
    }

    els.autoPresetSummary.innerHTML = `
        <strong class="text-slate-900 font-bold text-sm block mb-1">${preset.label || 'AI Watermark Cleaner'}</strong>
        <span class="text-slate-500 text-xs leading-relaxed block">${preset.description || 'Detects Gemini video watermarks and cleans them using WebCodecs & local AI.'}</span>
    `;
}

function renderMetadata(metadata) {
    if (!els.metadata) return;
    if (!metadata) {
        els.metadata.innerHTML = '<p class="text-xs text-slate-400 font-medium px-4 py-2">Waiting to load video...</p>';
        return;
    }
    const reference = isReferenceGeminiVideoSize(metadata.width, metadata.height);
    els.metadata.innerHTML = `
        <dl class="divide-y divide-slate-100 text-xs">
            <div class="px-4 py-2 flex justify-between"><dt class="text-slate-500 font-medium">Resolution</dt><dd class="font-bold text-slate-800">${metadata.width} x ${metadata.height}</dd></div>
            <div class="px-4 py-2 flex justify-between"><dt class="text-slate-500 font-medium">Duration</dt><dd class="font-bold text-slate-800">${formatSeconds(metadata.duration)}</dd></div>
            <div class="px-4 py-2 flex justify-between"><dt class="text-slate-500 font-medium">Frame Rate</dt><dd class="font-bold text-slate-800">${metadata.frameRate.toFixed(2)} fps</dd></div>
            <div class="px-4 py-2 flex justify-between"><dt class="text-slate-500 font-medium">Bitrate</dt><dd class="font-bold text-slate-800">${formatBitrate(metadata.averageBitrate)}</dd></div>
            <div class="px-4 py-2 flex justify-between"><dt class="text-slate-500 font-medium">Watermark Spec</dt><dd class="font-bold text-emerald-600">${reference ? '1920x1080 Confirmed' : 'Inferred (Experimental)'}</dd></div>
        </dl>
    `;
}

function renderDetection(detection) {
    if (!els.detection) return;
    if (!detection) {
        els.detection.innerHTML = '<p class="text-xs text-slate-400 font-medium px-4 py-2">Detect or Export directly</p>';
        return;
    }

    const best = detection.summary?.best || {};
    const bestLabel = detection.watermarkKind === 'veo-text'
        ? (best.templateId || detection.template?.id || 'Veo text')
        : (best.label || best.candidateId || detection.candidate?.label || 'unknown');
    const bestScore = Number.isFinite(best.meanConfidence)
        ? best.meanConfidence
        : Number.isFinite(best.meanNcc)
            ? best.meanNcc
            : null;
    els.detection.innerHTML = `
        <dl class="divide-y divide-slate-100 text-xs">
            <div class="px-4 py-2 flex justify-between"><dt class="text-slate-500 font-medium">Candidate</dt><dd class="font-bold text-slate-800">${bestLabel}</dd></div>
            <div class="px-4 py-2 flex justify-between"><dt class="text-slate-500 font-medium">Position</dt><dd class="font-bold text-slate-800">${detection.position.x}, ${detection.position.y}</dd></div>
            <div class="px-4 py-2 flex justify-between"><dt class="text-slate-500 font-medium">Size</dt><dd class="font-bold text-slate-800">${detection.position.width} x ${detection.position.height}</dd></div>
            <div class="px-4 py-2 flex justify-between"><dt class="text-slate-500 font-medium">Mean Score</dt><dd class="font-bold text-slate-800">${Number.isFinite(bestScore) ? bestScore.toFixed(3) : '-'}</dd></div>
            <div class="px-4 py-2 flex justify-between"><dt class="text-slate-500 font-medium">Votes</dt><dd class="font-bold text-slate-800">${best.votes || 0}/${detection.summary?.frameCount || 0}</dd></div>
            <div class="px-4 py-2 flex justify-between"><dt class="text-slate-500 font-medium">Status</dt><dd class="font-bold text-emerald-600">${detection.isConfident ? 'Ready for Export' : 'Low Confidence'}</dd></div>
        </dl>
    `;
}

function cleanupUrls() {
    if (state.originalUrl) URL.revokeObjectURL(state.originalUrl);
    if (state.processedUrl) URL.revokeObjectURL(state.processedUrl);
    state.originalUrl = null;
    state.processedUrl = null;
}

async function setFile(file) {
    const fileKind = getDebugFileKind(file);
    if (fileKind === 'image') {
        await routeImageFile(file);
        return;
    }
    if (fileKind !== 'video') {
        setStatus('Please select a video or image file.', 'warn');
        return;
    }

    cleanupUrls();
    state.file = file;
    state.metadata = null;
    state.detection = null;
    state.processedUrl = null;
    state.jobId++;

    state.originalUrl = URL.createObjectURL(file);
    if (els.originalVideo) {
        els.originalVideo.src = state.originalUrl;
        els.originalVideo.currentTime = 0;
    }
    if (els.processedVideo) {
        els.processedVideo.removeAttribute('src');
        els.processedVideo.load();
    }
    if (els.downloadBtn) {
        els.downloadBtn.removeAttribute('href');
        els.downloadBtn.removeAttribute('download');
    }
    if (els.originalEmpty) els.originalEmpty.hidden = true;
    updateCompareMode();
    renderMetadata(null);
    renderDetection(null);
    setProgress(0, 'Ready');
    setStatus('Reading video metadata...');
    updateButtons();

    try {
        const metadata = await inspectGeminiVideoFile(file);
        state.metadata = metadata;
        renderMetadata(metadata);
        applyAutomaticPreset(null, metadata, { silent: true });
        setStatus('Video loaded. Click Export Clean Video to start processing.');
    } catch (error) {
        console.error(error);
        setStatus(error.message || 'Failed to read video', 'error');
    } finally {
        updateButtons();
    }
}

async function routeImageFile(file) {
    try {
        setStatus('Routing to image processing...');
        await saveDebugFileHandoff(file, 'image');
        window.location.href = './dev-preview.html?fileHandoff=1';
    } catch (error) {
        console.error(error);
        setStatus('Failed to route image file.', 'error');
    }
}

function getDebugAlphaOptions() {
    return {
        alphaProfile: typeof window.__gwrVideoAlphaProfile === 'string'
            ? window.__gwrVideoAlphaProfile
            : undefined,
        alphaLowScale: Number.isFinite(window.__gwrVideoAlphaLowScale)
            ? window.__gwrVideoAlphaLowScale
            : undefined,
        alphaBodyScale: Number.isFinite(window.__gwrVideoAlphaBodyScale)
            ? window.__gwrVideoAlphaBodyScale
            : undefined,
        alphaEdgeBoost: Number.isFinite(window.__gwrVideoAlphaEdgeBoost)
            ? window.__gwrVideoAlphaEdgeBoost
            : undefined,
        alphaLocalRegion: typeof window.__gwrVideoAlphaLocalRegion === 'string'
            ? window.__gwrVideoAlphaLocalRegion
            : undefined,
        alphaLocalLowScale: Number.isFinite(window.__gwrVideoAlphaLocalLowScale)
            ? window.__gwrVideoAlphaLocalLowScale
            : undefined,
        alphaLocalBodyScale: Number.isFinite(window.__gwrVideoAlphaLocalBodyScale)
            ? window.__gwrVideoAlphaLocalBodyScale
            : undefined
    };
}

async function runDetection() {
    if (!state.file || state.running) return;
    const jobId = ++state.jobId;
    state.running = true;
    updateButtons();
    setProgress(0.05, 'Detecting...');
    setStatus('Scanning video frames for bottom-right watermark...');

    try {
        await yieldToBrowserFrame();
        const sampleCount = els.sampleCount ? (Number(els.sampleCount.value) || DEFAULT_SAMPLE_COUNT) : DEFAULT_SAMPLE_COUNT;
        const result = await detectGeminiVideoWatermark(state.file, {
            ...getDebugAlphaOptions(),
            sampleCount,
            onProgress: createDetectionProgressHandler(jobId, { start: 0.05, span: 0.9 }),
            yieldToMainThread: yieldToBrowserFrame
        });
        if (jobId !== state.jobId) return;
        state.metadata = result.metadata;
        state.detection = result.detection;
        renderMetadata(result.metadata);
        renderDetection(result.detection);
        setProgress(1, result.detection.isConfident ? 'Detection Complete' : 'Low Confidence');
        const preset = applyAutomaticPreset(result.detection, result.metadata, { silent: true });
        if (preset.id === 'relocated-review') {
            setStatus('Detection complete. Ready to export clean video.', result.detection.isConfident ? 'success' : 'warn');
        } else {
            setStatus(result.detection.isConfident ? 'Detection complete. Ready to export clean video.' : 'Watermark confidence is low, but ready to export.', result.detection.isConfident ? 'success' : 'warn');
        }
    } catch (error) {
        console.error(error);
        setStatus(error.message || 'Detection failed', 'error');
        setProgress(0, 'Detection failed');
    } finally {
        state.running = false;
        updateButtons();
    }
}

async function runExport() {
    if (!state.file || state.running) return;
    const jobId = ++state.jobId;
    state.running = true;
    updateButtons();
    setProgress(0, 'Starting');
    setStatus('Processing video frames locally. Please keep this tab open.');

    try {
        const sampleCount = els.sampleCount ? (Number(els.sampleCount.value) || DEFAULT_SAMPLE_COUNT) : DEFAULT_SAMPLE_COUNT;
        let detectionPayload = state.detection ? { metadata: state.metadata, detection: state.detection } : null;
        if (!detectionPayload) {
            setProgress(0.04, 'Detecting...');
            setStatus('Scanning for watermark candidates...');
            await yieldToBrowserFrame();
            const detected = await detectGeminiVideoWatermark(state.file, {
                ...getDebugAlphaOptions(),
                sampleCount,
                onProgress: createDetectionProgressHandler(jobId, { start: 0.04, span: 0.08 }),
                yieldToMainThread: yieldToBrowserFrame
            });
            if (jobId !== state.jobId) return;
            state.metadata = detected.metadata;
            state.detection = detected.detection;
            renderMetadata(detected.metadata);
            renderDetection(detected.detection);
            detectionPayload = { metadata: detected.metadata, detection: detected.detection };
            applyAutomaticPreset(detected.detection, detected.metadata, { silent: true });
        } else {
            applyAutomaticPreset(detectionPayload.detection, detectionPayload.metadata, { silent: true });
        }
        applyDebugControlOverrides();
        const denoiseBackend = (els.denoiseBackend && els.denoiseBackend.value) || DEFAULT_DENOISE_BACKEND;
        const allenkFdncnnRuntimeProfile = resolveAllenkFdncnnRuntimeProfile(detectionPayload?.detection?.position);
        const allenkFdncnnSigma = resolveDetectionAllenkFdncnnSigma(detectionPayload?.detection);
        const allenkFdncnnPadding = resolveDetectionAllenkFdncnnPadding(
            detectionPayload?.detection,
            allenkFdncnnRuntimeProfile
        );
        const allenkFdncnnRuntime = await resolveExportDenoiseRuntime(denoiseBackend, allenkFdncnnRuntimeProfile);
        const allenkFdncnnTemporalReuse = getAllenkFdncnnTemporalReuseConfig(allenkFdncnnRuntime);
        const debugAlphaOptions = getDebugAlphaOptions();
        if (jobId !== state.jobId) return;

        const alphaGain = els.alphaGain ? (Number(els.alphaGain.value) || DEFAULT_ALPHA_GAIN) : DEFAULT_ALPHA_GAIN;
        const adaptiveAlpha = els.adaptiveAlpha ? Boolean(els.adaptiveAlpha.checked) : DEFAULT_ADAPTIVE_ALPHA;
        const highQualityCleanup = els.highQualityCleanup ? Boolean(els.highQualityCleanup.checked) : DEFAULT_HIGH_QUALITY_CLEANUP;
        const edgeDenoiseStrength = els.edgeDenoiseStrength ? (Number(els.edgeDenoiseStrength.value) || 0) : 0;
        const residualCleanupStrength = els.residualCleanup ? (Number(els.residualCleanup.value) || 0) : 0;
        const videoBitrate = (els.videoBitrateMbps && Number(els.videoBitrateMbps.value) > 0)
            ? Number(els.videoBitrateMbps.value) * 1000 * 1000
            : DEFAULT_VIDEO_BITRATE;
        const allowLowConfidence = els.allowLowConfidence ? Boolean(els.allowLowConfidence.checked) : true;

        const result = await removeGeminiVideoWatermark(state.file, {
            alphaGain,
            adaptiveAlpha,
            highQualityCleanup,
            denoiseBackend,
            edgeDenoiseStrength,
            residualCleanupStrength,
            videoBitrate,
            ...debugAlphaOptions,
            sampleCount,
            detection: detectionPayload,
            allowLowConfidence,
            allenkFdncnnRuntime,
            allenkFdncnnSigma,
            allenkFdncnnPadding,
            allenkFdncnnTemporalReuse,
            yieldToMainThread: yieldToBrowserFrame,
            onProgress: ({ phase, progress, processedFrames, frameEstimate, metadata, detection }) => {
                if (jobId !== state.jobId) return;
                if (metadata) {
                    state.metadata = metadata;
                    renderMetadata(metadata);
                }
                if (detection) {
                    state.detection = detection;
                    renderDetection(detection);
                }
                if (phase === 'detect') {
                    setProgress(progress * 0.12, progress >= 1 ? 'Detection Complete' : 'Detecting...');
                } else if (phase === 'export') {
                    const exportProgress = 0.12 + progress * 0.88;
                    const frames = Number.isFinite(processedFrames) ? `${processedFrames} frames` : 'Processing';
                    setProgress(exportProgress, `Exporting ${frames}`);
                    setStatus(`Exporting clean video... Processed ${frames}.`);
                }
            }
        });
        if (jobId !== state.jobId) return;

        if (state.processedUrl) URL.revokeObjectURL(state.processedUrl);
        state.processedUrl = URL.createObjectURL(result.blob);
        if (els.processedVideo) {
            els.processedVideo.src = state.processedUrl;
            els.processedVideo.load();
        }
        if (els.processedEmpty) els.processedEmpty.hidden = true;
        updateCompareMode();
        syncProcessedToOriginal({ force: true });
        if (els.downloadBtn) {
            els.downloadBtn.style.display = 'flex';
            els.downloadBtn.onclick = () => {
                if (!state.processedUrl) return;
                const a = document.createElement('a');
                a.href = state.processedUrl;
                a.download = `${state.file.name.replace(/\.[^.]+$/, '')}_clean_video.mp4`;
                a.click();
            };
        }
        setProgress(1, 'Complete');
        const audioNote = result.audioCopied
            ? `Audio preserved: ${result.audioCodec || 'AAC'}.`
            : `Audio: ${result.audioSkipReason || 'None'}.`;
        setStatus(`Watermark removal complete! Processed ${result.processedFrames} frames. ${audioNote}`, 'success');
    } catch (error) {
        console.error(error);
        setStatus(error.message || 'Export failed', 'error');
    } finally {
        state.running = false;
        updateButtons();
    }
}

function reset() {
    state.jobId++;
    cleanupUrls();
    state.file = null;
    state.metadata = null;
    state.detection = null;
    state.processedUrl = null;

    if (els.originalVideo) {
        els.originalVideo.removeAttribute('src');
        els.originalVideo.load();
    }
    if (els.processedVideo) {
        els.processedVideo.removeAttribute('src');
        els.processedVideo.load();
    }
    if (els.downloadBtn) {
        els.downloadBtn.removeAttribute('href');
        els.downloadBtn.removeAttribute('download');
    }
    if (els.fileInput) els.fileInput.value = '';
    if (els.originalEmpty) els.originalEmpty.hidden = false;
    if (els.processedEmpty) els.processedEmpty.hidden = false;
    updateCompareMode();
    renderMetadata(null);
    renderDetection(null);
    applyPresetToControls(getAutomaticVideoPresetConfig());
    setProgress(0, 'Waiting for Video');
    setStatus('Ready to select video.');
    updateButtons();
}

function applyPresetToControls(config) {
    if (!config) return;
    renderAutoPresetSummary(config);
}

function applyRelocatedReviewPreset() {
    applyPresetToControls(getRelocatedReviewPresetConfig());
    setStatus('Relocated review preset applied.');
}

function applyAutomaticPreset(detection = state.detection, metadata = state.metadata, { silent = false } = {}) {
    const config = getAutomaticVideoPresetConfig(detection, metadata);
    applyPresetToControls(config);
    if (!silent) {
        setStatus(`Auto preset applied: ${config.label || 'Standard'}`);
    }
    return config;
}

function applyDebugControlOverrides() {
    if (els.adaptiveAlpha) applyVideoAdaptiveAlphaDebugOverride(els.adaptiveAlpha.checked);
    if (els.videoBitrateMbps) {
        applyVideoBitrateDebugOverride(
            Number(els.videoBitrateMbps.value) > 0
                ? Number(els.videoBitrateMbps.value) * 1000 * 1000
                : DEFAULT_VIDEO_BITRATE
        );
    }
}

function setupEvents() {
    if (els.dropzone && els.fileInput) {
        els.dropzone.addEventListener('click', () => {
            if (!state.running) els.fileInput.click();
        });
        els.fileInput.addEventListener('change', (event) => {
            const file = pickDebugUploadFile(event.target.files);
            if (file) setFile(file);
        });

        for (const eventName of ['dragenter', 'dragover']) {
            els.dropzone.addEventListener(eventName, (event) => {
                event.preventDefault();
                els.dropzone.dataset.dragging = 'true';
            });
        }
        for (const eventName of ['dragleave', 'drop']) {
            els.dropzone.addEventListener(eventName, (event) => {
                event.preventDefault();
                els.dropzone.dataset.dragging = 'false';
            });
        }
        els.dropzone.addEventListener('drop', (event) => {
            const file = pickDebugUploadFile(event.dataTransfer?.files);
            if (file) setFile(file);
        });
    }

    if (els.detectBtn) els.detectBtn.addEventListener('click', runDetection);
    if (els.processBtn) els.processBtn.addEventListener('click', runExport);
    if (els.resetBtn) els.resetBtn.addEventListener('click', reset);
    if (els.relocatedReviewPresetBtn) els.relocatedReviewPresetBtn.addEventListener('click', applyRelocatedReviewPreset);
    if (els.downloadBtn) {
        els.downloadBtn.addEventListener('click', (event) => {
            if (!state.processedUrl || state.running) event.preventDefault();
        });
    }
    if (els.playPauseBtn) els.playPauseBtn.addEventListener('click', togglePlayback);
    if (els.scrubber) {
        els.scrubber.addEventListener('input', (event) => {
            seekComparison(event.target.value);
        });
    }
    if (els.originalVideo) {
        els.originalVideo.addEventListener('loadedmetadata', updatePlaybackControls);
        els.originalVideo.addEventListener('timeupdate', () => {
            if (!els.originalVideo.paused) syncProcessedToOriginal();
            updatePlaybackControls();
        });
        els.originalVideo.addEventListener('pause', () => {
            if (els.processedVideo && !els.processedVideo.paused) els.processedVideo.pause();
            updatePlaybackControls();
        });
        els.originalVideo.addEventListener('ended', pauseComparison);
    }
    if (els.processedVideo) {
        els.processedVideo.addEventListener('loadedmetadata', () => {
            syncProcessedToOriginal({ force: true });
            updateCompareMode();
        });
    }
    window.addEventListener('beforeunload', cleanupUrls);
}

async function consumePendingVideoHandoff() {
    const params = new URLSearchParams(window.location.search);
    if (params.get('fileHandoff') !== '1') return;

    try {
        const record = await consumeDebugFileHandoff('video');
        if (!record?.file) return;
        await setFile(record.file);
        window.history.replaceState(null, '', window.location.pathname);
    } catch (error) {
        console.warn('video handoff unavailable:', error);
        setStatus(error.message || 'Failed to read pending video.', 'warn');
    }
}

async function init() {
    applyPresetToControls(getAutomaticVideoPresetConfig());

    if (!('VideoDecoder' in window) || !('VideoEncoder' in window)) {
        setStatus('WebCodecs is unavailable in this browser. Please use Chrome or Edge.', 'error');
    }

    renderMetadata(null);
    renderDetection(null);
    updateCompareMode();
    setProgress(0, 'Waiting for Video');
    setupEvents();
    updateButtons();
    await consumePendingVideoHandoff();
}

if (typeof document !== 'undefined') {
    if (document.readyState === 'loading') {
        document.addEventListener('DOMContentLoaded', init);
    } else {
        init();
    }
}
