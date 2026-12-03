"""
Detección y etiquetado de orificios de protoboard por MODELADO DE REJILLA.

Diferencia con la versión anterior (detectar_orificios2-2.py):
  - Antes: se filtraban los blobs contra una rejilla construida con esos mismos
    blobs, y las etiquetas se asignaban por orden de supervivencia.
  - Ahora: se ESTIMA la rejilla de forma robusta (rotación, pitch X/Y, origen),
    cada blob se asigna a una celda (fila, columna) y las celdas sin detección
    se marcan como "ocluido" conservando su posición esperada. Las etiquetas
    salen de la posición en la rejilla, nunca se renumeran.

Salidas (en --output-dir):
  resultado_etiquetado.png    imagen anotada
  orificios_etiquetados.json  lista {label, fila, columna, x, y, estado}
  rejilla_meta.json           parámetros de la rejilla + blobs descartados y motivo
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


# =========================================================
# ARGUMENTOS
# =========================================================

def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="Detecta y etiqueta orificios de protoboard modelando la rejilla."
    )
    p.add_argument("--input", default="prepo/Tomadas/recorte10.png")
    p.add_argument("--output-dir", default="Deteccion")

    g = p.add_argument_group("detector de blobs")
    g.add_argument("--min-area", type=float, default=30)
    g.add_argument("--max-area", type=float, default=150)
    g.add_argument("--min-circularity", type=float, default=0.8)
    g.add_argument("--min-inertia", type=float, default=0.1)

    g = p.add_argument_group("modelo de rejilla")
    g.add_argument("--lattice-tol", type=float, default=0.25,
                   help="Tolerancia (fracción del pitch) para asignar un blob a una celda.")
    g.add_argument("--min-row-points", type=int, default=4,
                   help="Mínimo de blobs para considerar una fila.")
    g.add_argument("--min-row-ratio", type=float, default=0.25,
                   help="Una fila debe tener al menos esta fracción de los blobs de la fila mayor.")
    g.add_argument("--min-col-ratio", type=float, default=0.3,
                   help="Fracción de filas centrales con detección para dar por real una columna.")
    g.add_argument("--max-col-gap", type=int, default=2,
                   help="Salto máximo en columnas (celdas) dentro de un mismo bloque.")
    g.add_argument("--channel-factor", type=float, default=1.8,
                   help="Salto vertical (x pitch) a partir del cual se considera un canal/frontera "
                        "de grupo; por debajo, la fila faltante se considera oculta.")
    g.add_argument("--rail-max-rows", type=int, default=2,
                   help="Un grupo extremo con <= este número de filas se considera riel.")
    return p.parse_args(argv)


# =========================================================
# 1) CARGA, PREPROCESO Y BLOBS
# =========================================================

def preprocess(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    return cv2.GaussianBlur(gray, (11, 11), 0)


def detect_blobs(gray, args):
    prm = cv2.SimpleBlobDetector_Params()
    prm.filterByColor = True
    prm.blobColor = 0
    prm.filterByArea = True
    prm.minArea = args.min_area
    prm.maxArea = args.max_area
    prm.filterByCircularity = True
    prm.minCircularity = args.min_circularity
    prm.filterByInertia = True
    prm.minInertiaRatio = args.min_inertia
    prm.filterByConvexity = False
    kps = cv2.SimpleBlobDetector_create(prm).detect(gray)
    return np.array([kp.pt for kp in kps], dtype=float).reshape(-1, 2)


# =========================================================
# 2) ROTACIÓN Y PITCH (estimación robusta con vecinos)
# =========================================================

def rot(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s], [s, c]])


def nearest_vectors(pts, k=4, chunk=400):
    """Vectores hacia los k vecinos más cercanos + su distancia."""
    n = len(pts)
    vecs, dists = [], []
    for i0 in range(0, n, chunk):
        blk = pts[i0:i0 + chunk]
        d = pts[None, :, :] - blk[:, None, :]
        dist = np.hypot(d[..., 0], d[..., 1])
        dist[np.arange(len(blk)), np.arange(i0, i0 + len(blk))] = np.inf
        idx = np.argsort(dist, axis=1)[:, :k]
        r = np.arange(len(blk))[:, None]
        vecs.append(d[r, idx])
        dists.append(dist[r, idx])
    return np.concatenate(vecs), np.concatenate(dists)


def estimate_rotation_and_pitch(pts):
    """Rotación mod 90° (media circular de 4*theta) y pitch X/Y mediano.
    Robusto: usa solo vecinos axiales de longitud ~ pitch; el texto y los
    componentes aportan pocos vectores y no mueven la mediana."""
    vec, dist = nearest_vectors(pts, k=4)
    d0 = np.median(dist[:, 0])
    m = (dist >= 0.7 * d0) & (dist <= 1.25 * d0)
    v = vec[m]
    ang = np.angle(np.mean(np.exp(4j * np.arctan2(v[:, 1], v[:, 0])))) / 4.0

    vr = v @ rot(-ang).T
    dx, dy = np.abs(vr[:, 0]), np.abs(vr[:, 1])
    axial = np.minimum(dx, dy) < 0.35 * np.maximum(dx, dy)
    horiz = axial & (dx > dy)
    vert = axial & (dy >= dx)
    px = float(np.median(dx[horiz])) if horiz.sum() >= 3 else float(d0)
    py = float(np.median(dy[vert])) if vert.sum() >= 3 else float(d0)
    return ang, px, py


# =========================================================
# 3) FILAS: picos en Y (robusto a blobs sueltos)
# =========================================================

def find_row_centers(y, pitch, min_count):
    bw = pitch / 6.0
    lo = y.min() - pitch
    nb = int(np.ceil((y.max() + pitch - lo) / bw)) + 1
    h, _ = np.histogram(y, bins=nb, range=(lo, lo + nb * bw))
    hs = np.convolve(h, np.ones(3), mode="same")
    centers = lo + (np.arange(nb) + 0.5) * bw
    peaks = []
    for i in np.argsort(-hs):
        if hs[i] < min_count:
            break
        if all(abs(centers[i] - c) >= 0.6 * pitch for c in peaks):
            peaks.append(centers[i])
    peaks = np.array(sorted(peaks))
    for _ in range(3):  # refinar con mediana
        for j, c in enumerate(peaks):
            sel = np.abs(y - c) <= 0.3 * pitch
            if sel.any():
                peaks[j] = np.median(y[sel])
    return peaks


def build_rows(q, py, px, args):
    centers = find_row_centers(q[:, 1], py, args.min_row_points)
    rows = []
    for c in centers:
        idx = np.where(np.abs(q[:, 1] - c) <= 0.3 * py)[0]
        if len(idx) < args.min_row_points:
            continue
        xs = np.sort(q[idx, 0])
        if len(xs) >= 3:  # coherencia con la rejilla horizontal (descarta texto)
            r = np.diff(xs) / px
            ok = (np.abs(r - np.round(r)) <= 0.2) & (np.round(r) >= 1)
            if ok.mean() < 0.5:
                continue
        rows.append({"y": float(np.median(q[idx, 1])), "idx": idx, "hidden": False})
    if not rows:
        return rows
    mx = max(len(r["idx"]) for r in rows)
    rows = [r for r in rows if len(r["idx"]) >= args.min_row_ratio * mx]
    rows.sort(key=lambda r: r["y"])
    return rows


def group_rows(rows, py, channel_factor):
    """Agrupa filas por saltos verticales. Un salto menor a channel_factor se
    considera continuidad: si equivale a >1 pitch, se insertan filas OCULTAS."""
    groups = [[rows[0]]]
    for prev, cur in zip(rows, rows[1:]):
        r = (cur["y"] - prev["y"]) / py
        if r >= channel_factor:
            groups.append([cur])
            continue
        n_miss = max(0, int(round(r)) - 1)
        for m in range(1, n_miss + 1):
            y = prev["y"] + m * (cur["y"] - prev["y"]) / (n_miss + 1)
            groups[-1].append({"y": float(y), "idx": np.array([], dtype=int), "hidden": True})
        groups[-1].append(cur)
    return groups


# =========================================================
# 4) REJILLA 1D (origen + pitch) Y COLUMNAS
# =========================================================

def fit_lattice(xs, p0, tol):
    """Ajusta x = x0 + k*p. Fase inicial por media circular y refinado por
    mínimos cuadrados SOLO sobre inliers (robusto a ruido y a símbolos)."""
    ph = 2 * np.pi * (xs / p0)
    x0 = (np.angle(np.mean(np.exp(1j * ph))) / (2 * np.pi)) * p0
    p = p0
    for t in (0.3, tol, tol, tol):
        k = np.round((xs - x0) / p)
        inl = np.abs(xs - (x0 + k * p)) <= t * p
        if inl.sum() >= 3 and np.ptp(k[inl]) >= 2:
            A = np.vstack([np.ones(inl.sum()), k[inl]]).T
            x0, p = np.linalg.lstsq(A, xs[inl], rcond=None)[0]
    return float(x0), float(p)


def assign_columns(q, idx, x0, p, tol):
    """idx -> {k: índice_blob} (el más cercano a la rejilla) + lista de rechazados."""
    best, rejected = {}, []
    for i in idx:
        kf = (q[i, 0] - x0) / p
        k = int(round(kf))
        res = abs(kf - k)
        if res > tol:
            rejected.append(int(i))
            continue
        if k in best:
            j = best[k]
            if res < abs((q[j, 0] - x0) / p - k):
                rejected.append(int(j))
                best[k] = int(i)
            else:
                rejected.append(int(i))
        else:
            best[k] = int(i)
    return best, rejected


def largest_chain(support, max_gap):
    """support: {k: peso}. Devuelve (kmin, kmax) de la cadena con más soporte,
    donde columnas consecutivas están a <= max_gap celdas."""
    ks = sorted(support)
    if not ks:
        return None
    chains, cur = [], [ks[0]]
    for k in ks[1:]:
        if k - cur[-1] > max_gap:
            chains.append(cur)
            cur = []
        cur.append(k)
    chains.append(cur)
    best = max(chains, key=lambda c: sum(support[k] for k in c))
    return best[0], best[-1]


# =========================================================
# 5) PIPELINE PRINCIPAL
# =========================================================

def run(pts, args):
    n = len(pts)
    if n < 8:
        raise RuntimeError(f"Solo {n} blobs detectados: no hay datos suficientes para modelar la rejilla.")

    ang, px, py = estimate_rotation_and_pitch(pts)
    c0 = pts.mean(axis=0)
    q = (pts - c0) @ rot(-ang).T          # coordenadas "enderezadas"

    def back(x, y):                        # rejilla -> imagen
        return (np.array([[x, y]]) @ rot(ang).T + c0)[0]

    rows = build_rows(q, py, px, args)
    if len(rows) < 2:
        raise RuntimeError("No se encontraron filas válidas; revise parámetros del detector.")
    groups = group_rows(rows, py, args.channel_factor)

    # --- rieles vs bloque central (por patrón de espaciado, no por conteos) ---
    rail_groups, central_groups = [], list(groups)
    if len(groups) > 1 and len(groups[0]) <= args.rail_max_rows:
        rail_groups.append(central_groups.pop(0))
    if len(central_groups) > 1 and len(central_groups[-1]) <= args.rail_max_rows:
        rail_groups.append(central_groups.pop(-1))
    central_rows = [r for g in central_groups for r in g]

    discarded = {}  # idx -> motivo
    assigned = set()
    cells = []      # dicts finales

    # --- bloque central ---
    cidx = np.concatenate([r["idx"] for r in central_rows if len(r["idx"])])
    x0c, pc = fit_lattice(q[cidx, 0], px, args.lattice_tol)

    row_maps = []
    support = {}
    n_real_rows = sum(1 for r in central_rows if not r["hidden"])
    for r in central_rows:
        best, rej = assign_columns(q, r["idx"], x0c, pc, args.lattice_tol)
        for i in rej:
            discarded[i] = "fuera_de_rejilla_x"
        row_maps.append(best)
        for k in best:
            support[k] = support.get(k, 0) + 1
    min_sup = max(2, int(np.ceil(args.min_col_ratio * n_real_rows)))
    chain = largest_chain({k: v for k, v in support.items() if v >= min_sup}, args.max_col_gap)
    if chain is None:
        raise RuntimeError("No se pudo identificar ninguna columna del bloque central.")
    kmin, kmax = chain

    for ri, (r, best) in enumerate(zip(central_rows, row_maps)):
        name = chr(ord("a") + ri)
        for k in range(kmin, kmax + 1):
            j = k - kmin + 1
            if k in best:
                i = best[k]
                x, y = pts[i]
                state = "detectado"
                assigned.add(i)
            else:
                x, y = back(x0c + k * pc, r["y"])
                state = "ocluido"
            cells.append({"label": f"{name}{j}", "fila": name, "columna": j,
                          "x": float(x), "y": float(y), "estado": state})
        for k, i in best.items():
            if not (kmin <= k <= kmax):
                discarded[i] = "fuera_del_bloque_central"

    # --- rieles ---
    n_rail_rows = sum(len(g) for g in rail_groups)
    names = (["PWR_T+", "PWR_T-", "PWR_B-", "PWR_B+"] if n_rail_rows == 4
             else [f"PWR{i + 1}" for i in range(n_rail_rows)])
    rail_row_counter = 0
    for g in rail_groups:
        gidx = np.concatenate([r["idx"] for r in g if len(r["idx"])]) if any(len(r["idx"]) for r in g) else None
        gnames = names[rail_row_counter:rail_row_counter + len(g)]
        rail_row_counter += len(g)
        if gidx is None or len(gidx) < 3:
            for i in (gidx if gidx is not None else []):
                discarded[int(i)] = "riel_sin_datos_suficientes"
            continue
        x0r, pr = fit_lattice(q[gidx, 0], px, args.lattice_tol)
        maps, sup = [], {}
        for r in g:
            best, rej = assign_columns(q, r["idx"], x0r, pr, args.lattice_tol)
            for i in rej:
                discarded[i] = "fuera_de_rejilla_x"
            maps.append(best)
            for k in best:
                sup[k] = sup.get(k, 0) + 1
        chain_r = largest_chain(sup, args.max_col_gap)
        if chain_r is None:
            continue
        rmin, rmax = chain_r
        for r, best, nm in zip(g, maps, gnames):
            partners = [m for m in maps if m is not best]
            for k in range(rmin, rmax + 1):
                j = k - rmin + 1
                if k in best:
                    i = best[k]
                    x, y = pts[i]
                    state = "detectado"
                    assigned.add(i)
                elif any(k in m for m in partners):
                    # el par vertical SÍ tiene orificio aquí -> está tapado en esta fila
                    x, y = back(x0r + k * pr, r["y"])
                    state = "ocluido"
                else:
                    continue  # hueco físico del riel (o tapado en ambas filas): no se inventa
                cells.append({"label": f"{nm}_{j}", "fila": nm, "columna": j,
                              "x": float(x), "y": float(y), "estado": state})
            for k, i in best.items():
                if not (rmin <= k <= rmax):
                    discarded[i] = "fuera_del_riel"

    # --- blobs que ninguna fila reclamó ---
    claimed = set(int(i) for r in rows for i in r["idx"])
    for i in range(n):
        if i not in assigned and i not in discarded:
            discarded[i] = "sin_fila_valida" if i not in claimed else "sin_celda"

    n_cols = kmax - kmin + 1
    tipo = ("MINI (~170 puntos)" if n_cols <= 20
            else "ESTANDAR / half-size (~400 puntos)" if n_cols <= 35
            else "FULL-SIZE (~830 puntos)")

    meta = {
        "rotacion_grados": float(np.degrees(ang)),
        "pitch_x_px": float(pc),
        "pitch_y_px": float(py),
        "filas_centrales": len(central_rows),
        "filas_centrales_ocultas": sum(1 for r in central_rows if r["hidden"]),
        "columnas_centrales": n_cols,
        "filas_de_riel": n_rail_rows,
        "tipo": tipo,
        "blobs_crudos": n,
        "detectados": sum(1 for c in cells if c["estado"] == "detectado"),
        "ocluidos": sum(1 for c in cells if c["estado"] == "ocluido"),
        "descartados": len(discarded),
        "descartados_por_motivo": {m: list(discarded.values()).count(m) for m in set(discarded.values())},
    }
    disc_list = [{"x": float(pts[i, 0]), "y": float(pts[i, 1]), "motivo": m}
                 for i, m in discarded.items()]
    return cells, meta, disc_list


# =========================================================
# 6) DIBUJO Y GUARDADO
# =========================================================

def draw(img, cells, disc):
    out = img.copy()
    for d in disc:
        cv2.circle(out, (int(round(d["x"])), int(round(d["y"]))), 3, (0, 215, 255), 1)
    for c in cells:
        xi, yi = int(round(c["x"])), int(round(c["y"]))
        if c["estado"] == "detectado":
            cv2.circle(out, (xi, yi), 6, (0, 255, 0), 1)
            col = (255, 0, 0)
        else:
            cv2.circle(out, (xi, yi), 6, (0, 0, 255), 1)
            cv2.line(out, (xi - 4, yi - 4), (xi + 4, yi + 4), (0, 0, 255), 1)
            cv2.line(out, (xi - 4, yi + 4), (xi + 4, yi - 4), (0, 0, 255), 1)
            col = (0, 0, 200)
        cv2.putText(out, c["label"], (xi - 10, yi - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.27, col, 1, cv2.LINE_AA)
    return out


def main(argv=None):
    args = parse_args(argv)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    img = cv2.imread(args.input)
    if img is None:
        raise FileNotFoundError(f"No se pudo cargar la imagen de entrada: {args.input}")

    pts = detect_blobs(preprocess(img), args)
    print("Blobs crudos detectados:", len(pts))

    cells, meta, disc = run(pts, args)

    print(f"Rotación estimada: {meta['rotacion_grados']:.2f}°  "
          f"pitch X={meta['pitch_x_px']:.1f}px  pitch Y={meta['pitch_y_px']:.1f}px")
    print(f"Tipo: {meta['tipo']} | filas centrales: {meta['filas_centrales']} "
          f"({meta['filas_centrales_ocultas']} ocultas) | columnas: {meta['columnas_centrales']} "
          f"| filas de riel: {meta['filas_de_riel']}")
    print(f"Detectados: {meta['detectados']} | ocluidos: {meta['ocluidos']} | "
          f"descartados: {meta['descartados']} {meta['descartados_por_motivo']}")

    if not cv2.imwrite(str(out_dir / "resultado_etiquetado.png"), draw(img, cells, disc)):
        raise RuntimeError("No se pudo guardar la imagen de resultado.")
    with open(out_dir / "orificios_etiquetados.json", "w", encoding="utf-8") as f:
        json.dump(cells, f, indent=2, ensure_ascii=False)
    with open(out_dir / "rejilla_meta.json", "w", encoding="utf-8") as f:
        json.dump({"meta": meta, "descartados": disc}, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
