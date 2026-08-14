/**
 * Watermark engine main module
 * Coordinate watermark detection, alpha map calculation, and removal operations
 */

import { getEmbeddedAlphaMap } from './embeddedAlphaMaps.js';
import { removeWatermark } from './blendModes.js';
import { removeRepeatedWatermarkLayers } from './multiPassRemoval.js';
import { processWatermarkImageData } from './watermarkProcessor.js';
import {
    interpolateAlphaMap,
    detectAdaptiveWatermarkRegion,
    computeRegionSpatialCorrelation
} from './adaptiveDetector.js';
import {
    detectWatermarkConfig,
    calculateWatermarkPosition,
} from './watermarkConfig.js';
export { detectWatermarkConfig, calculateWatermarkPosition } from './watermarkConfig.js';

function createRuntimeCanvas(width, height) {
    if (typeof OffscreenCanvas !== 'undefined') {
        return new OffscreenCanvas(width, height);
    }

    if (typeof document !== 'undefined') {
        const canvas = document.createElement('canvas');
        canvas.width = width;
        canvas.height = height;
        return canvas;
    }

    throw new Error('Canvas runtime not available');
}

function getCanvasContext2D(canvas) {
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    if (!ctx) {
        throw new Error('Failed to get 2D canvas context');
    }
    return ctx;
}

/**
 * Watermark engine class
 * Coordinate watermark detection, alpha map calculation, and removal operations
 */
export class WatermarkEngine {
    constructor() {
        this.alphaMaps = {};
    }

    static async create() {
        return new WatermarkEngine();
    }

    /**
     * Get alpha map from background captured image based on watermark size
     * @param {number} size - Watermark size (48 or 96)
     * @returns {Promise<Float32Array>} Alpha map
     */
    async getAlphaMap(size) {
        if (
            size === '96-20260520' ||
            size === '96-outline-light' ||
            size === '96-outline-dark' ||
            size === '36-v2'
        ) {
            if (this.alphaMaps[size]) return this.alphaMaps[size];
            const alphaMap = getEmbeddedAlphaMap(size);
            if (!alphaMap) {
                throw new Error(`Missing embedded alpha map for size ${size}`);
            }
            this.alphaMaps[size] = alphaMap;
            return alphaMap;
        }

        // For non-standard watermark size, interpolate from 96x96 alpha map.
        if (size !== 48 && size !== 96) {
            if (this.alphaMaps[size]) return this.alphaMaps[size];
            const alpha96 = await this.getAlphaMap(96);
            const interpolated = interpolateAlphaMap(alpha96, 96, size);
            this.alphaMaps[size] = interpolated;
            return interpolated;
        }

        // If cached, return directly
        if (this.alphaMaps[size]) {
            return this.alphaMaps[size];
        }

        const alphaMap = getEmbeddedAlphaMap(size);
        if (!alphaMap) {
            throw new Error(`Missing embedded alpha map for size ${size}`);
        }

        // Cache result
        this.alphaMaps[size] = alphaMap;

        return alphaMap;
    }

    /**
     * Remove watermark from image based on watermark size
     * @param {HTMLImageElement|HTMLCanvasElement} image - Input image
     * @returns {Promise<HTMLCanvasElement>} Processed canvas
     */
    async removeWatermarkFromImage(image, options = {}) {
        const now = () => {
            if (typeof globalThis.performance?.now === 'function') {
                return globalThis.performance.now();
            }
            return Date.now();
        };
        const canvas = createRuntimeCanvas(image.width, image.height);
        const ctx = getCanvasContext2D(canvas);
        const drawStartedAt = now();
        ctx.drawImage(image, 0, 0);
        const drawMs = now() - drawStartedAt;
        const readStartedAt = now();
        const originalImageData = ctx.getImageData(0, 0, canvas.width, canvas.height);
        const getImageDataMs = now() - readStartedAt;
        const alpha48 = await this.getAlphaMap(48);
        const alpha96 = await this.getAlphaMap(96);
        const alpha96NewMargin = await this.getAlphaMap('96-20260520');
        const alpha96OutlineLight = await this.getAlphaMap('96-outline-light');
        const alpha96OutlineDark = await this.getAlphaMap('96-outline-dark');
        await this.getAlphaMap('36-v2');
        const processingStartedAt = now();
        let result = processWatermarkImageData(originalImageData, {
            alpha48,
            alpha96,
            alpha96Variants: {
                '20260520': alpha96NewMargin,
                'outline-light': alpha96OutlineLight,
                'outline-dark': alpha96OutlineDark
            },
            adaptiveMode: options.adaptiveMode,
            debugTimings: options.debugTimings === true,
            getAlphaMap: (size) => this.alphaMaps[size] || interpolateAlphaMap(alpha96, 96, size)
        });

        let targetImageData = result?.imageData || originalImageData;

        // Multi-Anchor Guarantee:
        // Scan all known candidate anchor positions and adaptive detector region.
        // For any position where watermark signal is present (or if pipeline was skipped),
        // apply direct reverse alpha removal!
        const candidateConfigs = [
            detectWatermarkConfig(canvas.width, canvas.height),
            { logoSize: 96, marginRight: 64, marginBottom: 64 },
            { logoSize: 96, marginRight: 192, marginBottom: 192 },
            { logoSize: 48, marginRight: 32, marginBottom: 32 },
            { logoSize: 48, marginRight: 96, marginBottom: 96 },
            { logoSize: 36, marginRight: 96, marginBottom: 96 }
        ];

        try {
            const adaptiveResult = detectAdaptiveWatermarkRegion(targetImageData, alpha96, { threshold: 0.04 });
            if (adaptiveResult?.region && adaptiveResult.region.x >= 0 && adaptiveResult.region.y >= 0) {
                const s = adaptiveResult.region.size || 96;
                candidateConfigs.unshift({
                    logoSize: s,
                    customPos: {
                        x: adaptiveResult.region.x,
                        y: adaptiveResult.region.y,
                        width: s,
                        height: s
                    }
                });
            }
        } catch (e) {
            console.warn('Adaptive region search notice:', e);
        }

        let forceCleared = false;
        for (const cfg of candidateConfigs) {
            const position = cfg.customPos || calculateWatermarkPosition(canvas.width, canvas.height, cfg);
            if (!position || position.x < 0 || position.y < 0 ||
                position.x + position.width > canvas.width ||
                position.y + position.height > canvas.height) {
                continue;
            }

            const size = cfg.logoSize || position.width;
            const alphaMap = (size === 48)
                ? alpha48
                : (this.alphaMaps[size] || interpolateAlphaMap(alpha96, 96, size));

            if (!alphaMap) continue;

            const score = computeRegionSpatialCorrelation({
                imageData: targetImageData,
                alphaMap,
                region: position
            });

            if (score > 0.04 || result?.meta?.source === 'skipped' || result?.meta?.reason === 'no-watermark-detected') {
                removeWatermark(targetImageData, alphaMap, position, { alphaGain: 1.25 });
                forceCleared = true;
            }
        }

        const processWatermarkImageDataMs = now() - processingStartedAt;
        const writeStartedAt = now();
        ctx.putImageData(targetImageData, 0, 0);
        const putImageDataMs = now() - writeStartedAt;
        canvas.__watermarkMeta = result.meta;
        canvas.__watermarkTiming = {
            drawMs,
            getImageDataMs,
            processWatermarkImageDataMs,
            putImageDataMs,
            processor: result.debugTimings ?? null
        };

        return canvas;
    }

    /**
     * Get watermark information (for display)
     * @param {number} imageWidth - Image width
     * @param {number} imageHeight - Image height
     * @returns {Object} Watermark information {size, position, config}
     */
    getWatermarkInfo(imageWidth, imageHeight) {
        const config = detectWatermarkConfig(imageWidth, imageHeight);
        const position = calculateWatermarkPosition(imageWidth, imageHeight, config);

        return {
            size: config.logoSize,
            position: position,
            config: config
        };
    }
}

export { removeRepeatedWatermarkLayers } from './multiPassRemoval.js';
