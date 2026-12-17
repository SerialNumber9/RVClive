"""FAISS .index quantization utility (SQ8 / IVF-PQ) to shrink memory 4x-8x."""

from __future__ import annotations

from pathlib import Path
from typing import Literal


def compress_faiss_index(
    input_index_path: str | Path,
    output_index_path: str | Path,
    mode: Literal["sq8", "ivf_pq"] = "sq8",
    pq_subquantizers: int = 32,
) -> dict[str, float | str]:
    """Compress an existing flat/IVF RVC FAISS index into SQ8 or IVF-PQ.

    Requires ``faiss-cpu`` (installed via ``pip install -e ".[gpu-cu128]"``).
    """
    try:
        import faiss  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "faiss is not installed. Run `pip install faiss-cpu` to compress RVC .index files."
        ) from exc

    in_path = Path(input_index_path)
    out_path = Path(output_index_path)
    src_index = faiss.read_index(str(in_path))
    ntotal = src_index.ntotal
    dim = src_index.d

    vectors = src_index.reconstruct_n(0, ntotal)

    if mode == "sq8":
        nlist = max(16, min(1024, int(ntotal ** 0.5)))
        quantizer = faiss.IndexFlatL2(dim)
        compressed = faiss.IndexIVFScalarQuantizer(
            quantizer, dim, nlist, faiss.ScalarQuantizer.QT_8bit
        )
    elif mode == "ivf_pq":
        nlist = max(16, min(1024, int(ntotal ** 0.5)))
        m = pq_subquantizers if dim % pq_subquantizers == 0 else 16
        quantizer = faiss.IndexFlatL2(dim)
        compressed = faiss.IndexIVFPQ(quantizer, dim, nlist, m, 8)
    else:
        raise ValueError(f"Unsupported compression mode: {mode}")

    compressed.train(vectors)
    compressed.add(vectors)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(compressed, str(out_path))

    orig_mb = in_path.stat().st_size / (1024 * 1024)
    new_mb = out_path.stat().st_size / (1024 * 1024)
    return {
        "mode": mode,
        "vectors": float(ntotal),
        "original_mb": round(orig_mb, 3),
        "compressed_mb": round(new_mb, 3),
        "ratio": round(orig_mb / max(new_mb, 1e-6), 2),
    }
