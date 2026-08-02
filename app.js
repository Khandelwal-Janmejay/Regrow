const canvas = document.getElementById('canvas');
const ctx = canvas.getContext('2d');
const nca = new NCAInference();

let currentClass = null;
let currentVariant = null;
let currentGrid = null;
let damageSnapshot = null;
let backgroundGrowth = null;
let isGrowing = false;
let currentDisplay = null;
let isDamageMode = false;
let hasAppliedDamage = false;

const classes = [
    { id: 0, name: 'Apple', emoji: '🍎' },
    { id: 1, name: 'Fire', emoji: '🔥' },
    { id: 2, name: 'Star', emoji: '⭐' },
    { id: 3, name: 'Warning Sign', emoji: '⚠️' },
    { id: 4, name: 'Red Heart', emoji: '❤️' }
];

const variants = [
    { id: 0, name: 'Apple Style' },
    { id: 1, name: 'Samsung Style' },
    { id: 2, name: 'Microsoft 3D Fluent Style' },
    { id: 3, name: 'WhatsApp Style' },
    { id: 4, name: 'Facebook Style' }
];

(async function init() {
    await nca.loadWeights();
    renderClassGrid();
    renderVariantGrid();
    updateStatus('Select a class and variant style, then click Start Growth');
})();

function renderClassGrid() {
    const grid = document.getElementById('classGrid');
    classes.forEach(cls => {
        const btn = document.createElement('button');
        btn.className = 'class-btn';
        btn.innerHTML = `${cls.emoji} ${cls.name}`;
        btn.dataset.classId = cls.id;
        btn.onclick = () => selectClass(cls.id, btn);
        grid.appendChild(btn);
    });
}

function renderVariantGrid() {
    const grid = document.getElementById('variantGrid');
    variants.forEach(variant => {
        const btn = document.createElement('button');
        btn.className = 'variant-btn';
        btn.textContent = variant.name;
        btn.dataset.variantId = variant.id;
        btn.onclick = () => selectVariant(variant.id, btn);
        grid.appendChild(btn);
    });
}

function selectClass(classId, btn) {
    document.querySelectorAll('.class-btn').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    currentClass = classId;
    document.getElementById('infoClass').textContent = classes[classId].name;
    checkStartEnabled();
}

function selectVariant(variantId, btn) {
    document.querySelectorAll('.variant-btn').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    currentVariant = variantId;
    document.getElementById('infoVariant').textContent = variants[variantId].name;
    checkStartEnabled();
}

function checkStartEnabled() {
    const startBtn = document.getElementById('startGrowthBtn');
    if (currentClass !== null && currentVariant !== null) {
        startBtn.disabled = false;
        updateStatus('Ready! Click Start Growth to begin');
    } else {
        startBtn.disabled = true;
        if (currentClass === null && currentVariant === null) {
            updateStatus('Select a class and variant style');
        } else if (currentClass === null) {
            updateStatus('Select a class');
        } else {
            updateStatus('Select a variant style');
        }
    }
}

document.getElementById('startGrowthBtn').onclick = () => {
    if (currentClass !== null && currentVariant !== null) {
        startGrowth();
    }
};

function startGrowth() {
    if (isDamageMode) {
        exitDamageMode();
    }
    hasAppliedDamage = false;
    damageSnapshot = null;

    currentGrid = nca.initGrid(currentClass, currentVariant);
    isGrowing = true;
    document.getElementById('infoStatus').textContent = 'Growing';
    updateStatus(`Growing ${classes[currentClass].name} in ${variants[currentVariant].name}...`);
    growLoop(0);
}

async function growLoop(step) {
    if (!isGrowing || step > 150) {
        isGrowing = false;
        document.getElementById('infoStatus').textContent = 'Complete';
        updateStatus('Growth complete');
        return;
    }

    currentGrid = await nca.step(currentGrid);
    document.getElementById('infoStep').textContent = step;
    renderCanvas(currentGrid);

    requestAnimationFrame(() => growLoop(step + 1));
}

function renderCanvas(grid, mask = null) {
    const rgba = nca.getRGBA(grid);
    const imageData = new ImageData(rgba, 40, 40);

    const offscreen = document.createElement('canvas');
    offscreen.width = 40;
    offscreen.height = 40;
    const offCtx = offscreen.getContext('2d');

    if (mask) {
        offCtx.putImageData(damageSnapshot, 0, 0);
        const current = offCtx.getImageData(0, 0, 40, 40);

        for (let i = 0; i < rgba.length; i += 4) {
            const pixelIdx = i / 4;
            if (mask[pixelIdx] === 0) {
                current.data[i] = rgba[i];
                current.data[i + 1] = rgba[i + 1];
                current.data[i + 2] = rgba[i + 2];
                current.data[i + 3] = rgba[i + 3];
            }
        }
        offCtx.putImageData(current, 0, 0);
        currentDisplay = current;
    } else {
        offCtx.putImageData(imageData, 0, 0);
        currentDisplay = imageData;
    }

    ctx.clearRect(0, 0, 400, 400);
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(offscreen, 0, 0, 400, 400);
}

document.getElementById('damageBtn').onclick = () => {
    if (!currentGrid || !currentDisplay) return;

    if (!isDamageMode) {
        isDamageMode = true;
        document.getElementById('damageBtn').textContent = 'Exit Damage Mode';
        document.getElementById('damageBtn').style.background = '#ff4444';
        document.getElementById('damageBtn').style.borderColor = '#ff4444';
        canvas.classList.add('damage-mode');
        updateStatus('Click anywhere on the canvas to damage that area');

        let indicator = document.getElementById('damageIndicator');
        if (!indicator) {
            indicator = document.createElement('div');
            indicator.id = 'damageIndicator';
            indicator.className = 'damage-mode-indicator';
            canvas.parentNode.insertBefore(indicator, canvas.nextSibling);
        }
        indicator.textContent = '🎯 DAMAGE MODE - Click to damage areas';
    } else {
        exitDamageMode();
    }
};

function exitDamageMode() {
    isDamageMode = false;
    document.getElementById('damageBtn').textContent = 'Apply Damage';
    document.getElementById('damageBtn').style.background = '#1a1a1a';
    document.getElementById('damageBtn').style.borderColor = '#333';
    canvas.classList.remove('damage-mode');

    const indicator = document.getElementById('damageIndicator');
    if (indicator) indicator.remove();

    if (hasAppliedDamage) {
        updateStatus('Damage applied — click Regrow');
    } else {
        updateStatus('Growth complete');
    }
}

canvas.addEventListener('click', (e) => {
    if (!isDamageMode || !currentDisplay) return;

    const rect = canvas.getBoundingClientRect();
    const canvasX = e.clientX - rect.left;
    const canvasY = e.clientY - rect.top;

    const gridX = Math.floor((canvasX / 400) * 40);
    const gridY = Math.floor((canvasY / 400) * 40);

    const imageData = new ImageData(new Uint8ClampedArray(currentDisplay.data), 40, 40);
    const damageRadius = 3;

    for (let y = 0; y < 40; y++) {
        for (let x = 0; x < 40; x++) {
            const dist = Math.sqrt((x - gridX) ** 2 + (y - gridY) ** 2);
            if (dist < damageRadius) {
                const idx = (y * 40 + x) * 4;
                imageData.data[idx + 0] = 0;
                imageData.data[idx + 1] = 0;
                imageData.data[idx + 2] = 0;
                imageData.data[idx + 3] = 0;
            }
        }
    }

    damageSnapshot = imageData;
    currentDisplay = imageData;
    hasAppliedDamage = true;

    const offscreen = document.createElement('canvas');
    offscreen.width = 40;
    offscreen.height = 40;
    const offCtx = offscreen.getContext('2d');
    offCtx.putImageData(imageData, 0, 0);

    ctx.clearRect(0, 0, 400, 400);
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(offscreen, 0, 0, 400, 400);

    updateStatus(`Damaged at (${gridX}, ${gridY}) - Keep clicking or exit damage mode`);
});

document.getElementById('regrowBtn').onclick = () => {
    if (!damageSnapshot || !currentGrid) return;

    if (isDamageMode) {
        exitDamageMode();
    }

    backgroundGrowth = nca.initGrid(currentClass, currentVariant);

    const mask = new Uint8Array(40 * 40);
    for (let i = 0; i < 40 * 40; i++) {
        mask[i] = damageSnapshot.data[i * 4 + 3] > 0 ? 1 : 0;
    }

    updateStatus('Regenerating...');
    document.getElementById('infoStatus').textContent = 'Regenerating';
    regrowLoop(0, mask);
};

async function regrowLoop(step, mask) {
    if (step > 150) {
        updateStatus('Regeneration complete');
        document.getElementById('infoStatus').textContent = 'Complete';
        return;
    }

    backgroundGrowth = await nca.step(backgroundGrowth);
    renderCanvas(backgroundGrowth, mask);

    requestAnimationFrame(() => regrowLoop(step + 1, mask));
}

document.getElementById('resetBtn').onclick = () => {
    if (isDamageMode) {
        exitDamageMode();
    }
    hasAppliedDamage = false;
    damageSnapshot = null;
    if (currentClass !== null && currentVariant !== null) startGrowth();
};

function updateStatus(msg) {
    document.getElementById('status').textContent = msg;
}