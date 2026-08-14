export function loadImage(file) {
    return new Promise((resolve, reject) => {
        const reader = new FileReader();
        reader.onload = (e) => {
            const img = new Image();
            img.onload = () => resolve(img);
            img.onerror = reject;
            img.src = e.target.result;
        };
        reader.onerror = reject;
        reader.readAsDataURL(file);
    });
}

export function setStatusMessage(message = '', type = '') {
    const el = document.getElementById('statusMessage') || document.getElementById('status');
    if (!el) return;
    if (!message) {
        el.textContent = 'Select an image to start cleaning.';
        el.className = 'min-h-[2rem] text-xs font-semibold text-slate-600 bg-slate-50 rounded-xl p-3 border border-slate-200 flex items-center';
        return;
    }
    el.textContent = message;
    if (type === 'error') {
        el.className = 'min-h-[2rem] text-xs font-semibold text-rose-800 bg-rose-50 rounded-xl p-3 border border-rose-300 flex items-center';
    } else if (type === 'warn') {
        el.className = 'min-h-[2rem] text-xs font-semibold text-amber-800 bg-amber-50 rounded-xl p-3 border border-amber-300 flex items-center';
    } else if (type === 'success') {
        el.className = 'min-h-[2rem] text-xs font-semibold text-emerald-800 bg-emerald-50 rounded-xl p-3 border border-emerald-300 flex items-center';
    } else {
        el.className = 'min-h-[2rem] text-xs font-semibold text-slate-600 bg-slate-50 rounded-xl p-3 border border-slate-200 flex items-center';
    }
}

const loadingOverlay = typeof document !== 'undefined'
    ? document.getElementById('loadingOverlay')
    : null;
export function showLoading(text = null) {
    if (!loadingOverlay) return;
    loadingOverlay.style.display = 'flex';
    const textEl = loadingOverlay.querySelector('p');
    if (textEl && text) textEl.textContent = text;
}

export function hideLoading() {
    if (!loadingOverlay) return;
    loadingOverlay.style.display = 'none';
}
