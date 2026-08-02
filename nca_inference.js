class NCAInference {
    constructor() {
        this.session = null;
        this.embeddings = null;
        this.ready = false;
    }

    async loadWeights() {
        this.session = await ort.InferenceSession.create('nca_step_inline.onnx');
        const response = await fetch('embeddings.json');
        this.embeddings = await response.json();
        this.ready = true;
        console.log('✓ ONNX model loaded with alive masking');
    }

    initGrid(classIdx, variantIdx) {
        const grid = new Float32Array(192 * 40 * 40);

        const classEmbed = this.embeddings.class_embed[classIdx];
        const variantEmbed = this.embeddings.variant_embed[variantIdx];
        const seed = [...classEmbed, ...variantEmbed];

        for (let c = 0; c < 64; c++) {
            const channelStart = (128 + c) * 40 * 40;
            for (let i = 0; i < 40 * 40; i++) {
                grid[channelStart + i] = seed[c];
            }
        }

        const centerIdx = 20 * 40 + 20;
        grid[3 * 40 * 40 + centerIdx] = 1.0;

        return grid;
    }

    async step(grid) {
        const inputTensor = new ort.Tensor('float32', grid, [1, 192, 40, 40]);
        const results = await this.session.run({ grid: inputTensor });
        return results.new_grid.data;
    }

    getRGBA(grid) {
        const w = 40, h = 40;
        const rgba = new Uint8ClampedArray(w * h * 4);

        for (let y = 0; y < h; y++) {
            for (let x = 0; x < w; x++) {
                const idx = y * w + x;
                const r = grid[0 * w * h + idx];
                const g = grid[1 * w * h + idx];
                const b = grid[2 * w * h + idx];
                const a = grid[3 * w * h + idx];

                rgba[idx * 4 + 0] = Math.max(0, Math.min(255, r * 255));
                rgba[idx * 4 + 1] = Math.max(0, Math.min(255, g * 255));
                rgba[idx * 4 + 2] = Math.max(0, Math.min(255, b * 255));
                rgba[idx * 4 + 3] = Math.max(0, Math.min(255, a * 255));
            }
        }

        return rgba;
    }
}