import {
    WatermarkEngine,
    detectWatermarkConfig,
    calculateWatermarkPosition
} from './core/watermarkEngine.js';
import {
    isConfirmedWatermarkDecision,
    resolveDisplayWatermarkInfo,
    resolveProcessedStatusPresentation
} from './core/watermarkDisplay.js';
import { canvasToBlob } from './core/canvasBlob.js';
import {
    loadImage,
    setStatusMessage,
    showLoading,
    hideLoading
} from './utils.js';
import {
    consumeDebugFileHandoff,
    getDebugFileKind,
    saveDebugFileHandoff
} from './shared/debugFileHandoff.js';

const TEXT = {
    loading: 'Loading resources...',
    size: 'Size',
    watermark: 'Detected Watermark',
    position: 'Position',
    status: 'Status',
    removed: 'Watermark Removed',
    skipped: 'No watermark detected, original image retained',
    visibleResidual: 'Processed, minor residual may remain',
    possibleContentDamage: 'Best result generated, please inspect watermark area',
    mixedQualityWarning: 'Best result generated',
    unsupported: 'Clipboard copy unsupported',
    copied: 'Copied to Clipboard!',
    copy: 'Copy Result',
    copyFailed: 'Copy Failed',
    unsupportedFile: 'Please select JPG, PNG, or WebP image.',
    fileTooLarge: 'Images over 20MB are skipped.',
    skippedLargeImages: 'Skipped images over 20MB.',
    handoffVideo: 'Routing to video tool...',
    progress: 'Processing progress',
    pending: 'Waiting to process',
    loadingImage: 'Reading image...',
    processing: 'Processing...',
    processFailed: 'Processing failed'
};

let enginePromise = null;
let currentItem = null;
let imageQueue = [];
let processedCount = 0;
let activeBatchId = 0;

const uploadArea = document.getElementById('dropzone') || document.getElementById('uploadArea');
const fileInput = document.getElementById('fileInput');
const singlePreview = document.getElementById('singlePreview');
const multiPreview = document.getElementById('multiPreview');
const imageList = document.getElementById('imageList');
const progressText = document.getElementById('progressText');
const originalImage = document.getElementById('originalImage');
const processedImage = document.getElementById('processedImage');
const originalInfo = document.getElementById('originalInfo');
const processedInfo = document.getElementById('processedInfo');
const downloadBtn = document.getElementById('downloadBtn');
const copyBtn = document.getElementById('copyBtn');
const resetBtn = document.getElementById('resetBtn');
const batchResetBtn = document.getElementById('batchResetBtn');
const originalOverlay = document.getElementById('originalOverlay');
const sliderHandle = document.getElementById('sliderHandle');

async function getEngine() {
    if (!enginePromise) {
        enginePromise = WatermarkEngine.create().catch((error) => {
            enginePromise = null;
            throw error;
        });
    }
    return enginePromise;
}

function getEstimatedWatermarkInfo(item) {
    if (!item?.originalImg) return null;
    const { width, height } = item.originalImg;
    const config = detectWatermarkConfig(width, height);
    const position = calculateWatermarkPosition(width, height, config);
    return {
        size: config.logoSize,
        position,
        config
    };
}

function cleanupCurrentItem() {
    if (!currentItem) return;
    if (currentItem.originalUrl) URL.revokeObjectURL(currentItem.originalUrl);
    if (currentItem.processedUrl) URL.revokeObjectURL(currentItem.processedUrl);
    currentItem = null;
}

function cleanupBatchItems() {
    activeBatchId++;
    imageQueue.forEach((item) => {
        if (item.originalUrl) URL.revokeObjectURL(item.originalUrl);
        if (item.processedUrl) URL.revokeObjectURL(item.processedUrl);
    });
    imageQueue = [];
    processedCount = 0;
}

function syncImageSliderDimensions() {
    if (processedImage && originalImage && processedImage.clientWidth > 0) {
        originalImage.style.width = `${processedImage.clientWidth}px`;
        originalImage.style.height = `${processedImage.clientHeight}px`;
    }
}

function loadDemoImages() {
    if (!currentItem && (!imageQueue || imageQueue.length === 0)) {
        const sideBySide = document.getElementById('sideBySideContainer') || document.getElementById('singlePreview');
        if (sideBySide) {
            sideBySide.style.display = sideBySide.classList.contains('grid') ? 'grid' : 'block';
        }
        if (originalImage) {
            originalImage.src = './demo-before.webp';
            originalImage.style.display = 'block';
        }
        if (processedImage) {
            processedImage.src = './demo-after.webp';
            processedImage.style.display = 'block';
        }
        const origEmpty = document.getElementById('originalEmpty') || document.getElementById('imageEmptyPrompt');
        const procEmpty = document.getElementById('processedEmpty');
        if (origEmpty) origEmpty.style.display = 'none';
        if (procEmpty) procEmpty.style.display = 'none';
        if (originalInfo) originalInfo.innerHTML = '<span class="text-xs text-slate-400 font-semibold">Demo Before (With Watermark)</span>';
        if (processedInfo) {
            processedInfo.style.display = 'block';
            processedInfo.innerHTML = '<span class="text-xs text-emerald-600 font-bold">Demo After (Clean)</span>';
        }
    }
}

async function init() {
    try {
        showLoading(TEXT.loading);

        getEngine().catch((error) => {
            console.warn('main thread engine warmup failed:', error);
        });

        hideLoading();
        setupEventListeners();
        setupSlider();
        loadDemoImages();
        await consumePendingImageHandoff();
    } catch (error) {
        hideLoading();
        console.error('initialize error:', error);
    }
}

function setupEventListeners() {
    const targetDropzone = document.getElementById('dropzone') || document.getElementById('uploadArea');
    const targetFileInput = document.getElementById('fileInput');

    if (targetDropzone && targetFileInput) {
        targetDropzone.addEventListener('click', (e) => {
            if (e.target !== targetFileInput) {
                targetFileInput.click();
            }
        });
        targetFileInput.addEventListener('change', handleFileSelect);

        document.addEventListener('dragover', (e) => {
            e.preventDefault();
            targetDropzone.setAttribute('data-dragging', 'true');
        });

        document.addEventListener('dragleave', (e) => {
            if (e.clientX === 0 && e.clientY === 0) {
                targetDropzone.removeAttribute('data-dragging');
            }
        });

        document.addEventListener('drop', (e) => {
            e.preventDefault();
            targetDropzone.removeAttribute('data-dragging');
            if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
                handleFiles(Array.from(e.dataTransfer.files));
            }
        });
    }

    document.addEventListener('paste', (e) => {
        const items = e.clipboardData?.items || [];
        const files = [];
        for (let i = 0; i < items.length; i++) {
            if (items[i].kind === 'file') {
                files.push(items[i].getAsFile());
            }
        }
        if (files.length > 0) handleFiles(files);
    });

    window.addEventListener('resize', syncImageSliderDimensions);

    if (resetBtn) resetBtn.addEventListener('click', reset);
    if (batchResetBtn) batchResetBtn.addEventListener('click', reset);
    window.addEventListener('beforeunload', () => {
        cleanupBatchItems();
    });
}

function reset() {
    cleanupCurrentItem();
    cleanupBatchItems();
    if (multiPreview) multiPreview.style.display = 'none';
    if (fileInput) fileInput.value = '';
    if (imageList) imageList.innerHTML = '';
    updateProgress();
    if (copyBtn) copyBtn.style.display = 'none';
    if (downloadBtn) downloadBtn.style.display = 'none';
    setStatusMessage('');
    loadDemoImages();
}

function handleFileSelect(e) {
    handleFiles(Array.from(e.target.files));
}

async function handleFiles(files) {
    setStatusMessage('');

    const list = Array.from(files || []).filter(Boolean);
    const videoFile = list.find((file) => getDebugFileKind(file) === 'video');
    if (videoFile) {
        await routeVideoFile(videoFile);
        return;
    }

    const imageFiles = list.filter((file) => getDebugFileKind(file) === 'image');
    if (imageFiles.length === 0) {
        setStatusMessage(TEXT.unsupportedFile, 'warn');
        return;
    }

    const validImageFiles = imageFiles.filter((file) => file.size <= 20 * 1024 * 1024);
    if (validImageFiles.length === 0) {
        setStatusMessage(TEXT.fileTooLarge, 'warn');
        return;
    }

    if (validImageFiles.length < imageFiles.length) {
        setStatusMessage(TEXT.skippedLargeImages, 'warn');
    }

    if (validImageFiles.length > 1) {
        processBatch(validImageFiles);
        return;
    }

    const validFile = validImageFiles[0];
    cleanupCurrentItem();
    cleanupBatchItems();
    if (multiPreview) multiPreview.style.display = 'none';
    if (imageList) imageList.innerHTML = '';
    currentItem = {
        id: Date.now(),
        file: validFile,
        name: validFile.name,
        originalImg: null,
        processedMeta: null,
        processedBlob: null,
        originalUrl: null,
        processedUrl: null
    };

    if (singlePreview) singlePreview.style.display = 'block';
    processSingle(currentItem);
}

function createDebugImageItem(file, index) {
    return {
        id: `${Date.now()}-${index}`,
        file,
        name: file.name,
        status: 'pending',
        originalImg: null,
        processedMeta: null,
        processedBlob: null,
        originalUrl: null,
        processedUrl: null
    };
}

function processBatch(files) {
    cleanupCurrentItem();
    cleanupBatchItems();

    imageQueue = files.map(createDebugImageItem);
    if (multiPreview) multiPreview.style.display = 'block';
    if (imageList) imageList.innerHTML = '';
    updateProgress();
    imageQueue.forEach((item) => createImageCard(item));
    if (multiPreview) multiPreview.scrollIntoView({ behavior: 'smooth', block: 'start' });

    const batchId = activeBatchId;
    processQueue(batchId);
}

async function routeVideoFile(file) {
    try {
        showLoading(TEXT.handoffVideo);
        await saveDebugFileHandoff(file, 'video');
        window.location.assign('./video-preview.html?fileHandoff=1');
    } catch (error) {
        hideLoading();
        console.error(error);
        setStatusMessage(error.message || 'Failed to open video tool.', 'warn');
    }
}

async function consumePendingImageHandoff() {
    const params = new URLSearchParams(window.location.search);
    if (params.get('fileHandoff') !== '1') return;

    try {
        const record = await consumeDebugFileHandoff('image');
        if (!record?.file) return;
        await handleFiles([record.file]);
        window.history.replaceState(null, '', window.location.pathname);
    } catch (error) {
        console.warn('image handoff unavailable:', error);
        setStatusMessage(error.message || 'Failed to load image.', 'warn');
    }
}

function renderSingleImageMeta(item) {
    if (!item?.originalImg || !originalInfo) return;

    const watermarkInfo = resolveDisplayWatermarkInfo(
        item,
        getEstimatedWatermarkInfo(item)
    );
    if (!watermarkInfo) return;

    originalInfo.innerHTML = `
        <p>${TEXT.size}: ${item.originalImg.width}x${item.originalImg.height}</p>
        <p>${TEXT.watermark}: ${watermarkInfo.size}x${watermarkInfo.size}</p>
        <p>${TEXT.position}: (${watermarkInfo.position.x},${watermarkInfo.position.y})</p>
    `;
}

function getProcessedStatusPresentation(item) {
    const presentation = resolveProcessedStatusPresentation(item);
    return {
        label: TEXT[presentation.messageKey] || presentation.messageKey,
        tone: presentation.tone
    };
}

function renderSingleProcessedMeta(item) {
    if (!item?.originalImg) return;

    const watermarkInfo = resolveDisplayWatermarkInfo(
        item,
        getEstimatedWatermarkInfo(item)
    );
    const showWatermarkInfo = watermarkInfo && isConfirmedWatermarkDecision(item);
    const statusPresentation = getProcessedStatusPresentation(item);

    if (processedInfo) {
        processedInfo.innerHTML = `
            <p>${TEXT.size}: ${item.originalImg.width}x${item.originalImg.height}</p>
            ${showWatermarkInfo ? `<p>${TEXT.watermark}: ${watermarkInfo.size}x${watermarkInfo.size}</p>` : ''}
            ${showWatermarkInfo ? `<p>${TEXT.position}: (${watermarkInfo.position.x},${watermarkInfo.position.y})</p>` : ''}
            <p class="${statusPresentation.tone === 'warning' ? 'text-amber-600' : 'text-emerald-600'} font-bold">${TEXT.status}: ${statusPresentation.label}</p>
        `;
    }

    const statusBox = document.getElementById('statusMessage') || document.getElementById('status');
    if (statusBox) {
        if (statusPresentation.label === TEXT.skipped || item.processedMeta?.reason === 'no-watermark-detected') {
            statusBox.innerHTML = `<span>⚠️ <strong>Notice:</strong> Watermark candidate executed with best-effort restoration.</span>`;
            statusBox.className = 'min-h-[2rem] text-xs font-semibold text-amber-800 bg-amber-50 rounded-xl p-3 border border-amber-300 flex items-center';
        } else {
            statusBox.innerHTML = `<span>✨ <strong>Watermark Removed Successfully!</strong> Original background restored.</span>`;
            statusBox.className = 'min-h-[2rem] text-xs font-semibold text-emerald-800 bg-emerald-50 rounded-xl p-3 border border-emerald-300 flex items-center';
        }
    }
}

async function processSingle(item) {
    try {
        const origEmpty = document.getElementById('originalEmpty') || document.getElementById('imageEmptyPrompt');
        const procEmpty = document.getElementById('processedEmpty');
        if (origEmpty) origEmpty.style.display = 'none';
        if (procEmpty) procEmpty.style.display = 'none';

        const sideBySide = document.getElementById('sideBySideContainer') || document.getElementById('singlePreview');
        if (sideBySide) {
            sideBySide.style.display = sideBySide.classList.contains('grid') ? 'grid' : 'block';
        }

        if (processedInfo) processedInfo.style.display = 'none';

        setStatusMessage('Processing image with AI Reverse Alpha...');
        showLoading('Processing image...');
        const img = await loadImage(item.file);
        item.originalImg = img;
        item.originalUrl = img.src;

        if (originalImage) {
            originalImage.src = img.src;
            originalImage.style.display = 'block';
        }

        if (processedImage) {
            processedImage.src = img.src;
            processedImage.style.display = 'block';
        }

        renderSingleImageMeta(item);

        const processed = await processImageWithBestPath(item.file, img);
        hideLoading();

        item.processedMeta = processed.meta;
        item.processedBlob = processed.blob;
        item.processedUrl = URL.createObjectURL(processed.blob);

        if (originalImage) originalImage.src = item.originalUrl;
        if (processedImage) processedImage.src = item.processedUrl;

        if (processedInfo) processedInfo.style.display = 'block';

        if (copyBtn) {
            copyBtn.style.display = 'flex';
            copyBtn.onclick = () => copyImage(item);
        }

        if (downloadBtn) {
            downloadBtn.style.display = 'flex';
            downloadBtn.onclick = () => downloadImage(item);
        }

        renderSingleProcessedMeta(item);
    } catch (error) {
        hideLoading();
        console.error(error);
        setStatusMessage(error?.message || 'Failed to process image', 'error');
    }
}

function createImageCard(item) {
    const card = document.createElement('div');
    card.id = `card-${item.id}`;
    card.className = 'batch-card';
    card.innerHTML = `
        <div class="batch-comparison">
            <div class="batch-pane original">
                <span class="batch-pane-label">Original (Before)</span>
                <img id="original-${item.id}" class="batch-image" draggable="false" alt="" />
            </div>
            <div class="batch-pane processed">
                <span class="batch-pane-label">Clean (After)</span>
                <img id="processed-${item.id}" class="batch-image" draggable="false" alt="" />
            </div>
        </div>
        <div class="batch-main">
            <h4 class="batch-title"></h4>
            <div class="batch-status" id="status-${item.id}"></div>
        </div>
        <div class="batch-actions">
            <button id="copy-${item.id}" class="batch-button primary" style="display: none;">
                <span>${TEXT.copy}</span>
            </button>
            <button id="download-${item.id}" class="batch-button secondary" style="display: none;">
                Download
            </button>
        </div>
    `;
    imageList.appendChild(card);

    const title = card.querySelector('.batch-title');
    title.textContent = typeof item.name === 'string' ? item.name : '';
    title.title = title.textContent;
    renderImageCardStatus(item);
}

function renderImageCardStatus(item) {
    const statusEl = document.getElementById(`status-${item.id}`);
    if (!statusEl) return;

    statusEl.classList.remove('text-emerald-600', 'text-amber-600');
    if (item.status === 'completed') {
        const presentation = getProcessedStatusPresentation(item);
        statusEl.textContent = presentation.label;
        statusEl.classList.add(presentation.tone === 'warning' ? 'text-amber-600' : 'text-emerald-600');
        return;
    }

    const labels = {
        pending: TEXT.pending,
        loading: TEXT.loadingImage,
        processing: TEXT.processing,
        failed: TEXT.processFailed
    };
    statusEl.textContent = labels[item.status] || item.status;
}

function updateProgress() {
    if (progressText) {
        progressText.textContent = `${TEXT.progress}: ${processedCount}/${imageQueue.length}`;
    }
}

async function processQueue(batchId) {
    for (let i = 0; i < imageQueue.length; i++) {
        if (activeBatchId !== batchId) break;

        const item = imageQueue[i];
        item.status = 'loading';
        renderImageCardStatus(item);

        try {
            const img = await loadImage(item.file);
            if (activeBatchId !== batchId) break;

            item.originalImg = img;
            item.originalUrl = img.src;

            const origImgEl = document.getElementById(`original-${item.id}`);
            if (origImgEl) origImgEl.src = img.src;

            item.status = 'processing';
            renderImageCardStatus(item);

            const processed = await processImageWithBestPath(item.file, img);
            if (activeBatchId !== batchId) break;

            item.processedMeta = processed.meta;
            item.processedBlob = processed.blob;
            item.processedUrl = URL.createObjectURL(processed.blob);

            const procImgEl = document.getElementById(`processed-${item.id}`);
            if (procImgEl) procImgEl.src = item.processedUrl;

            item.status = 'completed';
            renderImageCardStatus(item);

            const copyEl = document.getElementById(`copy-${item.id}`);
            const downloadEl = document.getElementById(`download-${item.id}`);

            if (copyEl) {
                copyEl.style.display = 'inline-flex';
                copyEl.onclick = () => copyImage(item);
            }
            if (downloadEl) {
                downloadEl.style.display = 'inline-flex';
                downloadEl.onclick = () => downloadImage(item);
            }
        } catch (error) {
            console.error(`batch item ${item.name} error:`, error);
            item.status = 'failed';
            renderImageCardStatus(item);
        }

        processedCount++;
        updateProgress();
    }
}

async function processImageWithBestPath(file, img) {
    const engine = await getEngine();
    const canvas = await engine.removeWatermarkFromImage(img);
    const blob = await canvasToBlob(canvas, 'image/png');
    return {
        canvas,
        blob,
        meta: canvas.__watermarkMeta
    };
}

async function copyImage(item) {
    if (!item?.processedBlob) return;
    if (!navigator.clipboard || !window.ClipboardItem) {
        setStatusMessage(TEXT.unsupported, 'warn');
        return;
    }
    try {
        await navigator.clipboard.write([
            new ClipboardItem({ [item.processedBlob.type || 'image/png']: item.processedBlob })
        ]);
        setStatusMessage(TEXT.copied, 'success');
    } catch (error) {
        console.error(error);
        setStatusMessage(TEXT.copyFailed, 'error');
    }
}

function downloadImage(item) {
    if (!item?.processedUrl) return;
    const a = document.createElement('a');
    a.href = item.processedUrl;
    a.download = `${item.name.replace(/\.[^.]+$/, '')}_clean.png`;
    a.click();
}

function setupSlider() {
    const container = document.getElementById('comparisonContainer');
    if (!container || !sliderHandle || !originalOverlay) return;

    let isDragging = false;

    function updateSliderPosition(clientX) {
        const rect = container.getBoundingClientRect();
        let x = clientX - rect.left;
        x = Math.max(0, Math.min(x, rect.width));
        const percentage = (x / rect.width) * 100;

        originalOverlay.style.width = `${percentage}%`;
        sliderHandle.style.left = `${percentage}%`;
    }

    sliderHandle.addEventListener('mousedown', (e) => {
        e.preventDefault();
        isDragging = true;
    });

    window.addEventListener('mousemove', (e) => {
        if (!isDragging) return;
        updateSliderPosition(e.clientX);
    });

    window.addEventListener('mouseup', () => {
        isDragging = false;
    });

    container.addEventListener('touchstart', (e) => {
        isDragging = true;
        updateSliderPosition(e.touches[0].clientX);
    });

    window.addEventListener('touchmove', (e) => {
        if (!isDragging) return;
        updateSliderPosition(e.touches[0].clientX);
    });

    window.addEventListener('touchend', () => {
        isDragging = false;
    });
}

if (typeof document !== 'undefined') {
    if (document.readyState === 'loading') {
        document.addEventListener('DOMContentLoaded', init);
    } else {
        init();
    }
}
