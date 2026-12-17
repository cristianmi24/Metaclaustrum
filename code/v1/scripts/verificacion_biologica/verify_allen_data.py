#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
verify_allen_data.py
====================
Replicacion con datos reales del Allen Institute (API publica
http://api.brain-map.org/api/v2/data/query.json) de dos claims
cuantitativos del paper CPCC (Caro et al.) sobre el claustrum.

CLAIM 1 (conectoma)
    "Una SVD del tensor de conectividad claustral del Allen Mouse Brain
    Connectivity Atlas revela que >87.4% de la varianza estructural esta
    capturada por los primeros 3 componentes principales."
    Matriz construida:  filas = experimentos de inyeccion del producto
    "ConnProj" (atlas de conectividad wild-type, rAAV) cuya inyeccion es
    cortical y cuyas proyecciones alcanzan el claustrum (CLA, id 583);
    columnas = estructuras destino; valor = projection_density (y como
    variante normalized_projection_volume) de los unionizes
    is_injection=false, hemisferio 3. Se reporta la varianza explicada
    acumulada de los 3 primeros componentes (SVD sobre la matriz cruda
    y sobre log1p), a nivel de experimento y agregada por area inyectada.

CLAIM 2 (receptores)
    "Gnao1 y Oprk1 muestran un premium de expresion de ~3x en el claustro
    comparado con corteza insular y estriado (p<0.001)."
    Ruta: Allen Mouse Brain Atlas (producto "Mouse", ISH). Por gen ->
    SectionDataSet (model::SectionDataSet, genes[id$eq...],
    products[abbreviation$eqMouse]) -> StructureUnionize en CLA (583),
    corteza insular AI (95) y estriado STR (477). Metrica:
    expression_energy (media por data set) y expression_density.
    Ademas (via b, opcional) grid_data/download a 100 um con el volumen
    de anotacion alineado, para t-test voxel-wise CLA vs AI / STR.

Estructuras clave (ontologia graph_id=1, verificadas por API):
    CLA = 583 (Claustrum, path /997/8/567/688/703/583/)
    AI  = 95  (Agranular insular area, path /997/8/567/688/695/315/95/)
    STR = 477 (Striatum, path /997/8/567/623/477/)

Uso:
    python verify_allen_data.py            # claim 1 + claim 2 (unionizes)
    python verify_allen_data.py --grids    # anade via b (grids 100um) claim 2
    python verify_allen_data.py --only 1   # solo claim 1
    python verify_allen_data.py --only 2   # solo claim 2

Salidas: resultados en stdout y en RESULTADOS_datos.json (este directorio).
Solo dependencias: requests (numpy/scipy se usan si estan disponibles,
con implementacion pura-Python de respaldo).
"""

from __future__ import annotations

import argparse
import gzip
import io
import json
import math
import os
import sys
import time
import zipfile
from collections import defaultdict

import requests

# --------------------------------------------------------------------------
# Configuracion general
# --------------------------------------------------------------------------
API = "http://api.brain-map.org/api/v2/data/query.json"
HERE = os.path.dirname(os.path.abspath(__file__))
CACHE_DIR = os.path.join(HERE, "cache")
RESULTS_JSON = os.path.join(HERE, "RESULTADOS_datos.json")
TIMEOUT = 180          # segundos por peticion HTTP
RETRIES = 4
CLA_PROJ_VOL_THRESHOLD = 0.01  # mm^3 de proyeccion en CLA (volumen CLA ~0.6 mm^3);
                               # filtra ruido numerico de unionizes ~1e-5
PAGE = 2000            # filas por pagina en queries paginadas
INJ_CHUNK = 40         # ids por query $in (limita longitud de URL)
SLEEP = 0.4            # pausa educada entre peticiones

CLA_ID = 583   # Claustrum
AI_ID = 95     # Agranular insular area (corteza insular en la ontologia ABA1)
STR_ID = 477   # Striatum
ROOT_ID = 997
FIBER_TRACTS_ID = 1009

session = requests.Session()

try:  # opcionales
    import numpy as _np
except ImportError:
    _np = None
try:
    from scipy import stats as _scipy_stats
except ImportError:
    _scipy_stats = None


# --------------------------------------------------------------------------
# Cliente API con reintentos y cache en disco
# --------------------------------------------------------------------------
def api_query(criteria: str):
    """Ejecuta una query RMA contra la API de Allen. Devuelve la lista msg."""
    os.makedirs(CACHE_DIR, exist_ok=True)
    import hashlib
    key = hashlib.md5(criteria.encode("utf-8")).hexdigest()[:16]
    cache_file = os.path.join(CACHE_DIR, f"q_{key}.json")
    if os.path.exists(cache_file):
        with open(cache_file, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        if data.get("_criteria") == criteria:
            return data["msg"]
    last_err = None
    for attempt in range(RETRIES):
        try:
            r = session.get(API, params={"criteria": criteria}, timeout=TIMEOUT)
            j = r.json()
            if j.get("success") and isinstance(j.get("msg"), list):
                with open(cache_file, "w", encoding="utf-8") as fh:
                    json.dump({"_criteria": criteria, "msg": j["msg"]}, fh)
                return j["msg"]
            raise RuntimeError(f"API error: {str(j.get('msg'))[:300]}")
        except Exception as exc:  # reintentos
            last_err = exc
            time.sleep(2.0 * (attempt + 1))
    raise RuntimeError(f"Fallo la query tras {RETRIES} intentos: {criteria[:120]} ... -> {last_err}")


def api_query_paginated(criteria: str):
    """Query con paginacion automatica (options [num_rows][start_row])."""
    out = []
    start = 0
    while True:
        crit = (f"{criteria},rma::options[num_rows${{eq}}{PAGE}][start_row${{eq}}{start}]"
                .replace("{eq}", "eq"))
        chunk = api_query(crit)
        if not chunk:
            break
        out.extend(chunk)
        if len(chunk) < PAGE:
            break
        start += PAGE
        time.sleep(SLEEP)
    return out


def chunked_ids(ids, size):
    for i in range(0, len(ids), size):
        yield ids[i:i + size]


# --------------------------------------------------------------------------
# Verificacion 1: conectoma (SVD)
# --------------------------------------------------------------------------
def get_connproj_dataset_ids():
    """Todos los SectionDataSet del producto ConnProj (no fallidos)."""
    crit = ("model::SectionDataSet,rma::criteria,"
            "products[abbreviation$eqConnProj],[failed$eq'false']")
    rows = api_query_paginated(crit)
    ids = sorted({r["id"] for r in rows})
    return ids


def get_unionizes_at(structure_id: int):
    """Todos los ProjectionStructureUnionize en una estructura dada."""
    crit = f"model::ProjectionStructureUnionize,rma::criteria,structure[id$eq{structure_id}]"
    return api_query_paginated(crit)


def get_injection_unionizes(sds_ids):
    """Unionizes is_injection=true (con estructura) para lotes de data sets."""
    out = []
    for chunk in chunked_ids(sds_ids, INJ_CHUNK):
        crit = ("model::ProjectionStructureUnionize,rma::criteria,"
                f"section_data_set[id$in{','.join(map(str, chunk))}],"
                "[is_injection$eq'true'],rma::include,structure")
        out.extend(api_query_paginated(crit))
        time.sleep(SLEEP)
    return out


def primary_injection_area(inj_rows):
    """
    Estimacion del area de inyeccion primaria a partir de los unionizes
    is_injection=true: se toma la estructura inyectada de mayor
    projection_volume entre las de nivel de area (depth>=5; se excluyen
    root y fiber tracts). La API no expone primary_injection_structure
    para estos data sets, se documenta esta regla determinista.
    """
    best = None
    for r in inj_rows:
        s = r.get("structure")
        if not s:
            continue
        if s["id"] in (ROOT_ID, FIBER_TRACTS_ID):
            continue
        if s["depth"] < 5:
            continue
        if best is None or r["projection_volume"] > best["projection_volume"]:
            best = r
    return best


def get_target_unionizes(sds_ids):
    """
    Unionizes is_injection=false, hemisferio 3 (ambos hemisferios en la
    convencion de la API: hemisphere_id=3), solo campos necesarios,
    para construir la matriz experimentos x estructuras.
    """
    rows_out = []
    for chunk in chunked_ids(sds_ids, INJ_CHUNK):
        crit = ("model::ProjectionStructureUnionize,rma::criteria,"
                f"section_data_set[id$in{','.join(map(str, chunk))}],"
                "[is_injection$eq'false'],[hemisphere_id$eq3],"
                "rma::options[only$eqProjectionStructureUnionize.section_data_set_id,"
                "ProjectionStructureUnionize.structure_id,"
                "ProjectionStructureUnionize.projection_density,"
                "ProjectionStructureUnionize.normalized_projection_volume,"
                "ProjectionStructureUnionize.projection_volume]")
        rows_out.extend(api_query_paginated(crit))
        time.sleep(SLEEP)
    return rows_out


def get_structures_meta(structure_ids):
    meta = {}
    for chunk in chunked_ids(sorted(structure_ids), 150):
        crit = ("model::Structure,rma::criteria,"
                f"[id$in{','.join(map(str, chunk))}]")
        for m in api_query(crit):
            meta[m["id"]] = {"acronym": m["acronym"], "name": m["name"],
                             "depth": m["depth"],
                             "path": m["structure_id_path"]}
        time.sleep(SLEEP)
    return meta


def explained_variance_singular(A):
    """Varianza explicada acumulada de los 3 primeros PCs de A (SVD)."""
    if _np is not None:
        A = _np.asarray(A, dtype=float)
        s = _np.linalg.svd(A, compute_uv=False)
        var = s ** 2
        total = var.sum()
        if total <= 0:
            return None
        return float((var[:3].sum()) / total)
    # Respaldo en Python puro: autovalores de A^T A (power iteration + deflacion)
    n = len(A)
    p = len(A[0])
    C = [[sum(A[k][i] * A[k][j] for k in range(n)) for j in range(p)] for i in range(p)]
    total = sum(C[i][i] for i in range(p))
    top3 = 0.0
    for _ in range(3):
        v = [1.0] * p
        for _it in range(500):
            w = [sum(C[i][j] * v[j] for j in range(p)) for i in range(p)]
            norm = math.sqrt(sum(x * x for x in w))
            v = [x / norm for x in w]
        lam = sum(v[i] * sum(C[i][j] * v[j] for j in range(p)) for i in range(p))
        top3 += lam
        # deflacion
        for i in range(p):
            for j in range(p):
                C[i][j] -= lam * v[i] * v[j]
    return top3 / total


def verify_claim_1():
    print("=" * 78)
    print("CLAIM 1: SVD del tensor de conectividad claustral (Allen Mouse Brain Connectivity Atlas)")
    print("=" * 78)
    results = {"claim": 1}

    print("[1.1] Obteniendo experimentos del producto ConnProj ...")
    conn_ids = get_connproj_dataset_ids()
    print(f"      {len(conn_ids)} SectionDataSets ConnProj (failed=false)")
    results["n_connproj_total"] = len(conn_ids)
    conn_set = set(conn_ids)

    print("[1.2] Unionizes en CLA (id 583) para todos los productos ...")
    cla_rows = get_unionizes_at(CLA_ID)
    print(f"      {len(cla_rows)} unionizes totales en CLA")
    # experimentos ConnProj (no inyectados en CLA) cuyas proyecciones llegan al CLA
    cla_by_sds = defaultdict(list)
    for r in cla_rows:
        cla_by_sds[r["section_data_set_id"]].append(r)
    hit_ids = []
    for sds, rows in cla_by_sds.items():
        if sds in conn_set:
            proj = [r for r in rows if not r["is_injection"]]
            if proj and max(r["projection_volume"] for r in proj) >= CLA_PROJ_VOL_THRESHOLD:
                hit_ids.append(sds)
    hit_ids.sort()
    print(f"      {len(hit_ids)} experimentos ConnProj con proyeccion al CLA")
    results["n_connproj_reaching_CLA"] = len(hit_ids)
    if not hit_ids:
        results["status"] = "NO VERIFICABLE (sin experimentos)"
        return results

    print("[1.3] Determinando area de inyeccion (unionizes is_injection=true) ...")
    inj_rows = get_injection_unionizes(hit_ids)
    inj_by_sds = defaultdict(list)
    for r in inj_rows:
        inj_by_sds[r["section_data_set_id"]].append(r)
    sds_area = {}
    for sds in hit_ids:
        best = primary_injection_area(inj_by_sds.get(sds, []))
        if best is not None:
            sds_area[sds] = best["structure"]["id"]
    # path cortical: /997/8/567/688/  (cortical plate)
    need_meta = set(sds_area.values())
    meta = get_structures_meta(need_meta)
    cortical_sds = [sds for sds, sid in sds_area.items()
                    if meta.get(sid, {}).get("path", "").startswith("/997/8/567/688/")]
    print(f"      {len(cortical_sds)} de {len(hit_ids)} tienen inyeccion cortical")
    results["n_cortical_injections_reaching_CLA"] = len(cortical_sds)
    area_counts = defaultdict(int)
    for sds in cortical_sds:
        area_counts[meta[sds_area[sds]]["acronym"]] += 1
    results["injected_areas"] = dict(sorted(area_counts.items(), key=lambda kv: -kv[1]))
    if len(cortical_sds) < 3:
        results["status"] = "NO VERIFICABLE (pocas inyecciones corticales)"
        return results

    print("[1.4] Descargando unionizes destino (is_injection=false, hemisphere=3) ...")
    rows = get_target_unionizes(cortical_sds)
    print(f"      {len(rows)} unionizes descargados")

    # Matriz experimento x estructura
    dens = defaultdict(dict)     # (sds) -> {structure_id: projection_density}
    npv = defaultdict(dict)      # (sds) -> {structure_id: normalized_projection_volume}
    for r in rows:
        sds = r["section_data_set_id"]
        sid = r["structure_id"]
        if sid in (ROOT_ID, FIBER_TRACTS_ID):
            continue
        d = r.get("projection_density") or 0.0
        v = r.get("normalized_projection_volume") or 0.0
        if d > 0:
            dens[sds][sid] = max(d, dens[sds].get(sid, 0.0))
        if v > 0:
            npv[sds][sid] = max(v, npv[sds].get(sid, 0.0))
    struct_ids = set()
    for sds in cortical_sds:
        struct_ids |= set(dens[sds])
    meta_cols = get_structures_meta(struct_ids)
    print(f"      {len(struct_ids)} estructuras destino (columnas)")

    def build_matrix(vals):
        return [[vals[sds].get(sid, 0.0) for sid in sorted_structs] for sds in cortical_sds]

    sorted_structs = sorted(struct_ids)
    M_dens = build_matrix(dens)
    M_npv = build_matrix(npv)

    # Variante agregada por area inyectada (media entre experimentos del mismo area)
    def aggregate_by_area(vals):
        by_area = defaultdict(lambda: defaultdict(list))
        for sds in cortical_sds:
            aid = sds_area[sds]
            for sid, v in vals[sds].items():
                by_area[aid][sid].append(v)
        areas = sorted(by_area)
        M = [[(sum(by_area[aid].get(sid, [0.0])) / len(by_area[aid][sid])) if by_area[aid].get(sid) else 0.0
              for sid in sorted_structs] for aid in areas]
        return M, len(areas)

    M_dens_area, n_areas = aggregate_by_area(dens)
    M_npv_area, _ = aggregate_by_area(npv)

    def log1p_matrix(M):
        return [[math.log1p(x) for x in row] for row in M]

    variants = {
        "experimentos x estructuras, projection_density": M_dens,
        "experimentos x estructuras, projection_density, log1p": log1p_matrix(M_dens),
        "experimentos x estructuras, normalized_projection_volume": M_npv,
        "areas_inyectadas x estructuras, projection_density": M_dens_area,
        "areas_inyectadas x estructuras, normalized_projection_volume": M_npv_area,
    }
    results["svd_cumvar_top3"] = {}
    for name, M in variants.items():
        cum = explained_variance_singular(M)
        results["svd_cumvar_top3"][name] = cum
        print(f"      SVD [{name}]: varianza acumulada PC1-PC3 = {100*cum:.2f}%" if cum else
              f"      SVD [{name}]: no calculable")
    results["matrix_shape"] = {"rows": len(cortical_sds), "cols": len(sorted_structs)}
    results["top_injected_areas"] = dict(list(results["injected_areas"].items())[:12])
    results["top_target_structures"] = [
        {"id": sid, "acronym": meta_cols.get(sid, {}).get("acronym", f"id{sid}")}
        for sid in sorted_structs[:15]
    ]
    # guardar matriz densidad para reproducibilidad
    with open(os.path.join(HERE, "matriz_conectoma.json"), "w", encoding="utf-8") as fh:
        json.dump({
            "row_ids_experiments": cortical_sds,
            "col_structures": [{"id": sid,
                                "acronym": meta_cols.get(sid, {}).get("acronym", f"id{sid}")}
                               for sid in sorted_structs],
            "matrix_projection_density": M_dens,
        }, fh)
    print("      Matriz guardada en matriz_conectoma.json")
    return results


# --------------------------------------------------------------------------
# Verificacion 2: expresion de receptores (ABA ISH)
# --------------------------------------------------------------------------
GENES = {"Gnao1": 14457, "Oprk1": 18154, "Gria1": 14575}  # Mus musculus (verificado)
STRUCTURES = {"CLA": CLA_ID, "AI": AI_ID, "STR": STR_ID}


def get_aba_datasets(gene_id):
    crit = ("model::SectionDataSet,rma::criteria,"
            f"genes[id$eq{gene_id}],products[abbreviation$eqMouse]")
    rows = api_query(crit)
    return sorted({r["id"] for r in rows})


def get_expression_unionizes(sds_ids, structure_ids):
    out = []
    for chunk in chunked_ids(sds_ids, 50):
        crit = ("model::StructureUnionize,rma::criteria,"
                f"section_data_set[id$in{','.join(map(str, chunk))}],"
                f"structure[id$in{','.join(map(str, structure_ids))}]")
        out.extend(api_query(crit))
        time.sleep(SLEEP)
    return out


def welch_t(a, b):
    """t de Welch y p-valor bilateral (implementacion propia si no hay scipy)."""
    def mean(x):
        return sum(x) / len(x)
    def var(x):
        m = mean(x)
        return sum((xi - m) ** 2 for xi in x) / (len(x) - 1)
    if _scipy_stats is not None:
        t, p = _scipy_stats.ttest_ind(a, b, equal_var=False)
        return float(t), float(p)
    na, nb = len(a), len(b)
    va, vb = var(a), var(b)
    se = math.sqrt(va / na + vb / nb)
    if se == 0:
        return 0.0, 1.0
    t = (mean(a) - mean(b)) / se
    df = (va / na + vb / nb) ** 2 / ((va / na) ** 2 / (na - 1) + (vb / nb) ** 2 / (nb - 1))
    # p bilateral via t incompleta (integracion numerica de la densidad t)
    def t_pdf(x, d):
        return (math.gamma((d + 1) / 2) / (math.sqrt(d * math.pi) * math.gamma(d / 2))
                * (1 + x * x / d) ** (-(d + 1) / 2))
    N = 20000
    upper = abs(t)
    step = upper / N if upper > 0 else 1.0
    s = 0.0
    for i in range(N):
        x = (i + 0.5) * step
        s += t_pdf(x, df) * step
    p = 2 * s
    return t, min(p, 1.0)


def verify_claim_2():
    print("=" * 78)
    print("CLAIM 2: Expresion de Gnao1/Oprk1/Gria1 en CLA vs corteza insular (AI) vs estriado (STR)")
    print("=" * 78)
    results = {"claim": 2, "genes": {}}
    st_ids = list(STRUCTURES.values())
    for gene, gid in GENES.items():
        print(f"\n[{gene}] (gene id {gid})")
        sds = get_aba_datasets(gid)
        print(f"  data sets ABA (producto Mouse): {sds}")
        if not sds:
            results["genes"][gene] = {"status": "NO VERIFICABLE (sin data sets ABA)"}
            continue
        un = get_expression_unionizes(sds, st_ids)
        by = defaultdict(dict)  # sds -> {structure: (energy, density)}
        for r in un:
            e = r.get("expression_energy")
            d = r.get("expression_density")
            if e is not None:
                by[r["section_data_set_id"]][r["structure_id"]] = (e, d)
        per_struct = defaultdict(list)   # structure -> [energy por sds]
        per_struct_d = defaultdict(list)
        for sds, m in by.items():
            for sid, (e, d) in m.items():
                per_struct[sid].append(e)
                per_struct_d[sid].append(d or 0.0)
        gres = {"datasets": sds,
                "mean_expression_energy": {},
                "mean_expression_density": {},
                "n": {}}
        for name, sid in STRUCTURES.items():
            vals = per_struct.get(sid, [])
            gres["mean_expression_energy"][name] = (sum(vals) / len(vals)) if vals else None
            dvals = per_struct_d.get(sid, [])
            gres["mean_expression_density"][name] = (sum(dvals) / len(dvals)) if dvals else None
            gres["n"][name] = len(vals)
            print(f"  {name}: energy media = {gres['mean_expression_energy'][name]}, n={len(vals)}"
                  if vals else f"  {name}: SIN unionize")
        # ratios
        e_cla = gres["mean_expression_energy"]["CLA"]
        e_ai = gres["mean_expression_energy"]["AI"]
        e_str = gres["mean_expression_energy"]["STR"]
        gres["fold_CLA_vs_AI"] = (e_cla / e_ai) if (e_cla and e_ai) else None
        gres["fold_CLA_vs_STR"] = (e_cla / e_str) if (e_cla and e_str) else None
        # tests entre data sets (emparejables por sds cuando ambas estructuras existen)
        common = [sds for sds in by if CLA_ID in by[sds] and AI_ID in by[sds]]
        if len(common) >= 3:
            t, p = welch_t([by[s][CLA_ID][0] for s in common], [by[s][AI_ID][0] for s in common])
            gres["welch_CLA_vs_AI_datasets"] = {"t": t, "p": p, "n": len(common)}
        common2 = [sds for sds in by if CLA_ID in by[sds] and STR_ID in by[sds]]
        if len(common2) >= 3:
            t, p = welch_t([by[s][CLA_ID][0] for s in common2], [by[s][STR_ID][0] for s in common2])
            gres["welch_CLA_vs_STR_datasets"] = {"t": t, "p": p, "n": len(common2)}
        print(f"  fold CLA/AI = {gres['fold_CLA_vs_AI']}, fold CLA/STR = {gres['fold_CLA_vs_STR']}")
        results["genes"][gene] = gres
    return results


# --------------------------------------------------------------------------
# Via b del claim 2: grids a 100 um (opcional) + t-test voxel-wise
# --------------------------------------------------------------------------
def download_grid(sds_id, image_type, resolution=6):
    """
    Descarga y extrae del zip de grid_data un .nrrd (expression|annotation).
    Devuelve (header_dict, raw_bytes).
    """
    url = f"http://api.brain-map.org/grid_data/download/{sds_id}"
    params = {"image_type": image_type, "resolution": resolution}
    os.makedirs(CACHE_DIR, exist_ok=True)
    cache = os.path.join(CACHE_DIR, f"grid_{sds_id}_{image_type}_r{resolution}.nrrd")
    if os.path.exists(cache):
        with open(cache, "rb") as fh:
            return parse_nrrd(fh.read())
    r = session.get(url, params=params, timeout=600)
    r.raise_for_status()
    zf = zipfile.ZipFile(io.BytesIO(r.content))
    name = None
    for n in zf.namelist():
        if n.lower().endswith(".nrrd"):
            name = n
            break
    if name is None:
        raise RuntimeError("zip sin .nrrd")
    data = zf.read(name)
    with open(cache, "wb") as fh:
        fh.write(data)
    return parse_nrrd(data)


def parse_nrrd(data: bytes):
    """Parser NRRD minimo (NRRD.0001, encoding raw|gzip, little-endian)."""
    header_end = data.find(b"\n\n")
    if header_end < 0:
        header_end = data.find(b"\r\n\r\n")
    header_blob = data[:header_end].decode("ascii", errors="replace")
    body = data[header_end:]
    # quitar lineas con '#'
    lines = [l for l in header_blob.splitlines() if l.strip() and not l.startswith("#")]
    hdr = {}
    for line in lines[1:]:
        if ":" in line:
            k, v = line.split(":", 1)
            hdr[k.strip()] = v.strip()
    enc = hdr.get("encoding", "raw").lower()
    if enc == "gzip":
        body = gzip.decompress(body.lstrip(b"\r\n"))
    else:
        body = body.lstrip(b"\r\n")
    sizes = [int(x) for x in hdr["sizes"].replace("(", " ").replace(")", " ").replace(",", " ").split()]
    return hdr, body, sizes


def download_ccf_annotation_100():
    """
    Volumen de anotacion CCF (ccf_2017) a 100 um, NRRD gzip publico de Allen.
    Es el unico volumen de anotacion descargable alineado al CCF (los zips de
    grid_data/download de ISH no incluyen anotacion y el well-known file
    P56_Mouse_gridAnnotation_100micron.zip responde 404).
    """
    url = ("http://download.alleninstitute.org/informatics-archive/"
           "current-release/mouse_ccf/annotation/ccf_2017/annotation_100.nrrd")
    cache = os.path.join(CACHE_DIR, "annotation_100.nrrd")
    os.makedirs(CACHE_DIR, exist_ok=True)
    if os.path.exists(cache):
        with open(cache, "rb") as fh:
            data = fh.read()
    else:
        r = session.get(url, timeout=600)
        r.raise_for_status()
        data = r.content
        with open(cache, "wb") as fh:
            fh.write(data)
    hdr, body, sizes = parse_nrrd(data)
    import struct
    n = sizes[0] * sizes[1] * sizes[2]
    arr = struct.unpack("<" + "I" * n, body[:struct.calcsize("<" + "I" * n)])
    return arr, sizes


def download_energy_grid(sds_id, resolution=1):
    """
    Grid de expresion (energy) de un data set ISH. Los grid products de ABA
    se sirven a 200 um (67x41x58) independientemente del parametro resolution.
    Devuelve (valores, dims).
    """
    url = f"http://api.brain-map.org/grid_data/download/{sds_id}"
    params = {"image_type": "expression", "resolution": resolution}
    cache = os.path.join(CACHE_DIR, f"energygrid_{sds_id}.zip")
    os.makedirs(CACHE_DIR, exist_ok=True)
    if os.path.exists(cache):
        with open(cache, "rb") as fh:
            blob = fh.read()
    else:
        r = session.get(url, params=params, timeout=600)
        r.raise_for_status()
        blob = r.content
        with open(cache, "wb") as fh:
            fh.write(blob)
    zf = zipfile.ZipFile(io.BytesIO(blob))
    raw_name = [n for n in zf.namelist() if n.endswith(".raw")][0]
    mhd_name = [n for n in zf.namelist() if n.endswith(".mhd")][0]
    mhd = zf.read(mhd_name).decode("ascii", errors="replace")
    dims = None
    for line in mhd.splitlines():
        if line.startswith("DimSize"):
            dims = [int(x) for x in line.split("=")[1].split()]
    if dims is None:
        raise RuntimeError("mhd sin DimSize")
    raw = zf.read(raw_name)
    import struct
    n = dims[0] * dims[1] * dims[2]
    vals = struct.unpack("<" + "f" * n, raw[:struct.calcsize("<" + "f" * n)])
    return vals, dims


# Mascara de corteza insular en CCF 2017: la anotacion etiqueta solo las hojas
# de capa de AId/AIp/AIv (los padres 95/104/111/119 no aparecen como etiqueta)
INSULAR_CCF_LEAF_IDS = [120, 163, 344, 355, 314, 996, 328, 1101, 783, 831,
                        704, 694, 800, 675, 699]
CLA_CCF = 583
STRIATUM_CCF = {672, 477}  # caudoputamen (672) + STR/estriado ventral restante


def verify_claim_2_grids():
    print("")
    print("-" * 78)
    print("CLAIM 2 via (b): grids de expresion + anotacion CCF 2017, t-test voxel-wise")
    print("-" * 78)
    results = {"claim": "2b", "genes": {}}
    ann, ann_dims = download_ccf_annotation_100()
    nx, ny, nz = ann_dims
    print(f"  anotacion CCF 100 um: {nx}x{ny}x{nz} voxels")

    def ann_majority(i, j, k):
        """Etiqueta mayoritaria del bloque 2x2x2 de anotacion 100 um
        correspondiente al voxel (i,j,k) del grid de energia a 200 um."""
        from collections import Counter as _C
        votes = _C()
        for di in (0, 1):
            for dj in (0, 1):
                for dk in (0, 1):
                    ii = min(2 * i + di, nx - 1)
                    jj = min(2 * j + dj, ny - 1)
                    kk = min(2 * k + dk, nz - 1)
                    v = ann[ii + nx * (jj + ny * kk)]
                    if v > 0:
                        votes[v] += 1
        return votes.most_common(1)[0][0] if votes else 0

    for gene, gid in GENES.items():
        print()
        print(f"[{gene}]")
        sds = get_aba_datasets(gid)
        gene_res = {}
        # reference space 9 = P56 CCF; los rs 10 (flipped) se excluyen
        for sds_id in sds:
            j = api_query(f"model::SectionDataSet,rma::criteria,[id$eq{sds_id}]")
            rs = j[0]["reference_space_id"] if j else None
            if rs != 9:
                print(f"  sds {sds_id}: reference_space {rs} != 9, omitido (sin alineacion CCF)")
                gene_res[sds_id] = {"skipped": f"reference_space {rs}"}
                continue
            try:
                print(f"  sds {sds_id}: descargando grid de energia (200 um) ...")
                vals, dims = download_energy_grid(sds_id)
                ex, ey, ez = dims
                cla, ins, strv = [], [], []
                for i in range(ex):
                    for jj in range(ey):
                        base = (i * ey + jj) * ez
                        for k in range(ez):
                            e = vals[base + k]
                            if e < 0:      # -1 = fuera de seccion (sin datos)
                                continue
                            sid = ann_majority(i, jj, k)
                            if sid == CLA_CCF:
                                cla.append(e)
                            elif sid in INSULAR_CCF_LEAF_IDS:
                                ins.append(e)
                            elif sid in STRIATUM_CCF:
                                strv.append(e)
                res = {"sds": sds_id, "n_vox_CLA": len(cla),
                       "n_vox_insular": len(ins), "n_vox_striatum": len(strv)}
                if cla and ins:
                    res["mean_CLA"] = sum(cla) / len(cla)
                    res["mean_insular"] = sum(ins) / len(ins)
                    t, pv = welch_t(cla, ins)
                    res["welch_CLA_vs_insular"] = {"t": t, "p": p_round(pv)}
                if cla and strv:
                    res["mean_striatum"] = sum(strv) / len(strv)
                    # submuestreo para el test si hay muchisimos voxels
                    subs = strv[:50000]
                    t, pv = welch_t(cla, subs)
                    res["welch_CLA_vs_striatum"] = {"t": t, "p": p_round(pv)}
                gene_res[sds_id] = res
                print("   " + json.dumps({k: (round(v, 5) if isinstance(v, float) else v)
                                          for k, v in res.items()}, default=str))
            except Exception as exc:
                print(f"  ERROR en sds {sds_id}: {repr(exc)[:200]}")
                gene_res[sds_id] = {"error": repr(exc)[:300]}
        results["genes"][gene] = gene_res
    return results


def p_round(p):
    """Redondeo estable de p-valores muy pequenos."""
    if p < 1e-300:
        return 0.0
    return float(p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", type=int, choices=[1, 2], default=None)
    ap.add_argument("--grids", action="store_true",
                    help="anade la via b (grids 100 um) para el claim 2")
    args = ap.parse_args()

    all_results = {}
    if args.only in (None, 1):
        try:
            all_results["claim1"] = verify_claim_1()
        except Exception as exc:
            print(f"ERROR claim 1: {repr(exc)}")
            all_results["claim1"] = {"status": f"ERROR: {repr(exc)[:400]}"}
    if args.only in (None, 2):
        try:
            all_results["claim2"] = verify_claim_2()
        except Exception as exc:
            print(f"ERROR claim 2: {repr(exc)}")
            all_results["claim2"] = {"status": f"ERROR: {repr(exc)[:400]}"}
        if args.grids:
            try:
                all_results["claim2_grids"] = verify_claim_2_grids()
            except Exception as exc:
                print(f"ERROR claim 2 grids: {repr(exc)}")
                all_results["claim2_grids"] = {"status": f"ERROR: {repr(exc)[:400]}"}

    with open(RESULTS_JSON, "w", encoding="utf-8") as fh:
        json.dump(all_results, fh, indent=1, ensure_ascii=False)
    print(f"\nResultados guardados en {RESULTS_JSON}")


if __name__ == "__main__":
    main()
