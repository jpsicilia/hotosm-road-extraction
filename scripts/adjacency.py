#!/usr/bin/env python3
"""
Reconstruye la vecindad espacial entre teselas de train usando sus propias etiquetas.

Idea: las líneas de OSM se recortaron al marco de cada tesela. Una carretera que cruza el
borde común de dos teselas vecinas deja un extremo en x=256 en la de la izquierda y otro en
x=0 en la de la derecha, a la misma altura y, y con dirección opuesta exacta (son dos trozos
del mismo segmento recto de OSM). Lo mismo en vertical con y=256 / y=0.

Controles internos (no dependen de ninguna fuente externa):
  1. Dos teselas vecinas en horizontal están a la misma latitud: deben tener el mismo mpp.
  2. Si mpp depende de la latitud, dentro de un mosaico de Freetown las teselas 0.2954
     deben quedar todas AL SUR (filas mayores) de las 0.2953; en Stellenbosch, las 0.2477
     al sur de las 0.2478 (hemisferio sur: más al sur = cos menor = mpp menor).

Uso: python3 -I adjacency.py --train TRAIN.csv --test TEST.csv --out OUT_DIR
"""
import argparse
import collections
import csv
import json
import math
import os

from shapely import wkt

EDGE = 256.0
POS_TOL = 0.015            # px (las coordenadas vienen con 2 decimales)
ANG_TOL = 3.0              # grados
MIN_SEG_FOR_ANGLE = 1.0    # px: por debajo, la dirección es poco fiable por el redondeo
CITY = {"0.2953": "Freetown", "0.2954": "Freetown", "0.2985": "Nairobi",
        "0.2477": "Stellenbosch", "0.2478": "Stellenbosch"}
OPP = {"R": "L", "B": "T"}


def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def crossings(g):
    """(lado, posición sobre el borde, dirección hacia fuera en grados, largo del segmento)."""
    out = []
    for ls in getattr(g, "geoms", [g]):
        cs = list(ls.coords)
        if len(cs) < 2:
            continue
        for end in (0, -1):
            x, y = cs[end]
            nx, ny = cs[1] if end == 0 else cs[-2]
            dx, dy = x - nx, y - ny
            seg = math.hypot(dx, dy)
            if seg == 0:
                continue
            on_l, on_r, on_t, on_b = x == 0.0, x == EDGE, y == 0.0, y == EDGE
            if (on_l or on_r) and (on_t or on_b):
                continue  # esquina: ambigua
            side = "L" if on_l else "R" if on_r else "T" if on_t else "B" if on_b else None
            if side is None:
                continue
            out.append((side, y if side in ("L", "R") else x, math.degrees(math.atan2(dy, dx)), seg))
    return out


def ang_diff(a, b):
    d = (a - b) % 360.0
    return min(d, 360.0 - d)


def runs_test(seq):
    """Prueba de rachas de Wald–Wolfowitz para una secuencia binaria."""
    n1 = sum(seq)
    n2 = len(seq) - n1
    n = n1 + n2
    runs = 1 + sum(1 for i in range(1, n) if seq[i] != seq[i - 1])
    mu = 1 + 2 * n1 * n2 / n
    var = 2 * n1 * n2 * (2 * n1 * n2 - n) / (n * n * (n - 1))
    return runs, mu, (runs - mu) / math.sqrt(var)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--out", default=".")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    tr = read_csv(a.train)
    te = read_csv(a.test)
    mpp_of = {r["ID"]: r["metres_per_pixel"].strip() for r in tr}
    city_of = {k: CITY.get(v, "?") for k, v in mpp_of.items()}
    cross = {}
    for r in tr:
        g = wkt.loads(r["geometry"])
        if not g.is_empty:
            cl = crossings(g)
            if cl:
                cross[r["ID"]] = cl
    n_side = collections.Counter()
    for tid, cl in cross.items():
        for side, *_ in cl:
            n_side[(tid, side)] += 1

    index = collections.defaultdict(list)
    for tid, cl in cross.items():
        for side, pos, ang, seg in cl:
            index[(city_of[tid], side, round(pos * 100))].append((tid, pos, ang, seg))

    votes = collections.Counter()
    votes_ang = collections.Counter()
    for t_a, cl in cross.items():
        ca = city_of[t_a]
        for side, pos, ang, seg in cl:
            if side not in OPP:
                continue
            k = round(pos * 100)
            for kk in (k - 1, k, k + 1):
                for (t_b, posb, angb, segb) in index.get((ca, OPP[side], kk), []):
                    if t_b == t_a or abs(posb - pos) > POS_TOL:
                        continue
                    checked = seg >= MIN_SEG_FOR_ANGLE and segb >= MIN_SEG_FOR_ANGLE
                    if checked and ang_diff(ang, angb + 180.0) > ANG_TOL:
                        continue
                    key = (t_a, t_b, "H" if side == "R" else "V")
                    votes[key] += 1
                    votes_ang[key] += int(checked)

    fwd = collections.defaultdict(list)
    bwd = collections.defaultdict(list)
    for (t_a, t_b, kind), v in votes.items():
        fwd[(t_a, kind)].append((v, t_b))
        bwd[(t_b, kind)].append((v, t_a))
    for d in (fwd, bwd):
        for k in d:
            d[k].sort(reverse=True)

    accepted, stats = [], collections.Counter()
    for (t_a, t_b, kind), v in votes.items():
        sa, sb = ("R", "L") if kind == "H" else ("B", "T")
        na, nb = n_side[(t_a, sa)], n_side[(t_b, sb)]
        f, b = fwd[(t_a, kind)], bwd[(t_b, kind)]
        unique = (len(f) == 1 or f[0][0] > f[1][0]) and (len(b) == 1 or b[0][0] > b[1][0])
        mutual = f[0][1] == t_b and b[0][1] == t_a
        perfect = v == na == nb
        ok = mutual and unique and perfect and (v >= 2 or votes_ang[(t_a, t_b, kind)] >= 1)
        if ok:
            accepted.append((t_a, t_b, kind, v))
            stats[f"aceptada_{kind}_{'1cruce' if v == 1 else '2+cruces'}"] += 1
        else:
            stats["rechazada"] += 1

    # control 1: vecinas horizontales con el mismo mpp
    h_edges = [(x, y) for x, y, k, _ in accepted if k == "H"]
    h_same = sum(1 for x, y in h_edges if mpp_of[x] == mpp_of[y])

    # colocar teselas en una rejilla relativa (BFS)
    adj = collections.defaultdict(list)
    for t_a, t_b, kind, _ in accepted:
        dx, dy = (1, 0) if kind == "H" else (0, 1)
        adj[t_a].append((t_b, dx, dy))
        adj[t_b].append((t_a, -dx, -dy))
    pos, comp, clusters = {}, {}, []
    conflicts = 0
    for start in adj:
        if start in comp:
            continue
        cid = len(clusters)
        pos[start], comp[start] = (0, 0), cid
        members, stack = [start], [start]
        while stack:
            u = stack.pop()
            ux, uy = pos[u]
            for v, dx, dy in adj[u]:
                p = (ux + dx, uy + dy)
                if v in comp:
                    conflicts += pos[v] != p
                    continue
                comp[v], pos[v] = cid, p
                members.append(v)
                stack.append(v)
        clusters.append(members)
    collisions = 0
    for members in clusters:
        seen = collections.Counter(pos[m] for m in members)
        collisions += sum(c - 1 for c in seen.values() if c > 1)

    # control 2: orden norte-sur de los valores de mpp dentro de cada mosaico
    order_checks = collections.Counter()
    for members in clusters:
        rows = collections.defaultdict(list)
        for m in members:
            rows[mpp_of[m]].append(pos[m][1])
        for north, south in (("0.2953", "0.2954"), ("0.2478", "0.2477")):
            if rows.get(north) and rows.get(south):
                ok = max(rows[north]) < min(rows[south])
                order_checks[f"{north}->{south} {'coherente' if ok else 'INCOHERENTE'}"] += 1
                # misma fila con dos valores distintos = incoherente
    mixed_rows = 0
    for members in clusters:
        by_row = collections.defaultdict(set)
        for m in members:
            by_row[pos[m][1]].add(mpp_of[m])
        mixed_rows += sum(1 for s in by_row.values() if len(s) > 1)

    # tamaños de mosaico por ciudad
    print("== Vecindad reconstruida desde las etiquetas ==")
    print(f"Teselas de train con algún cruce de borde: {len(cross)} de {len(tr)}")
    print(f"Decisiones: {dict(stats)}")
    print(f"Control 1 — vecinas horizontales con el mismo mpp: {h_same} de {len(h_edges)}")
    print(f"Inconsistencias de posición (por arista y sentido): {conflicts} | dos teselas en la misma casilla: {collisions}")
    print(f"Control 2 — orden norte→sur de mpp dentro de cada mosaico: {dict(order_checks)} | filas con dos mpp distintos: {mixed_rows}")
    sizes_by_city = collections.defaultdict(list)
    for members in clusters:
        sizes_by_city[city_of[members[0]]].append(len(members))
    placed = sum(len(m) for m in clusters)
    print(f"Teselas colocadas en algún mosaico: {placed} | mosaicos: {len(clusters)}")
    for city, sizes in sorted(sizes_by_city.items()):
        sizes.sort(reverse=True)
        n_city = sum(1 for v in city_of.values() if v == city)
        print(f"  {city:12s} teselas train={n_city:5d} colocadas={sum(sizes):5d} mosaicos={len(sizes):4d} "
              f"mayores={sizes[:8]} | en mosaicos >=20: {sum(s for s in sizes if s >= 20)}")

    # ¿los IDs siguen un orden espacial?
    def num(t):
        return int(t.split("_")[1])
    d_h = [num(y) - num(x) for x, y, k, _ in accepted if k == "H"]
    d_v = [num(y) - num(x) for x, y, k, _ in accepted if k == "V"]
    def share_small(ds, lim):
        return sum(1 for d in ds if abs(d) <= lim) / len(ds) if ds else float("nan")
    print("\n== ¿Los IDs siguen un orden espacial? ==")
    print(f"Diferencia de ID entre vecinas horizontales: |Δ|<=1 {100*share_small(d_h, 1):.1f} %, |Δ|<=10 {100*share_small(d_h, 10):.1f} %, "
          f"mediana |Δ| = {sorted(abs(d) for d in d_h)[len(d_h)//2] if d_h else 'n/a'}")
    print(f"Diferencia de ID entre vecinas verticales:   |Δ|<=1 {100*share_small(d_v, 1):.1f} %, |Δ|<=10 {100*share_small(d_v, 10):.1f} %, "
          f"mediana |Δ| = {sorted(abs(d) for d in d_v)[len(d_v)//2] if d_v else 'n/a'}")
    all_ids = sorted([(num(r["ID"]), 1) for r in tr] + [(num(r["ID"]), 0) for r in te])
    nums = [n for n, _ in all_ids]
    print(f"Rango de ID: {nums[0]}–{nums[-1]} | números usados: {len(nums)} | huecos: {nums[-1] - nums[0] + 1 - len(nums)}")
    runs, mu, z = runs_test([s for _, s in all_ids])
    print(f"Rachas train/test en orden de ID: observadas={runs} esperadas al azar={mu:.0f} z={z:.2f}")
    te_mpp = {r["ID"]: r["metres_per_pixel"].strip() for r in te}
    city_seq = [CITY.get(mpp_of.get(f"ID_{n:06d}", te_mpp.get(f"ID_{n:06d}", "")), "?") for n in nums]
    same = sum(1 for i in range(1, len(city_seq)) if city_seq[i] == city_seq[i - 1]) / (len(city_seq) - 1)
    freq = collections.Counter(city_seq)
    expected = sum((c / len(city_seq)) ** 2 for c in freq.values())
    print(f"IDs consecutivos de la misma ciudad: {100*same:.1f} % (al azar se esperaría {100*expected:.1f} %)")

    with open(os.path.join(a.out, "train_mosaic.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["ID", "city", "mpp", "cluster", "col", "row", "cluster_size"])
        for r in tr:
            t = r["ID"]
            if t in comp:
                w.writerow([t, city_of[t], mpp_of[t], comp[t], pos[t][0], pos[t][1], len(clusters[comp[t]])])
            else:
                w.writerow([t, city_of[t], mpp_of[t], "", "", "", 0])
    with open(os.path.join(a.out, "adjacency_summary.json"), "w", encoding="utf-8") as f:
        json.dump({"stats": dict(stats), "h_same_mpp": [h_same, len(h_edges)], "conflicts": conflicts,
                   "collisions": collisions, "order_checks": dict(order_checks), "mixed_rows": mixed_rows,
                   "placed": placed, "clusters": len(clusters),
                   "sizes_by_city": {k: v for k, v in sizes_by_city.items()},
                   "runs": [runs, mu, z], "same_city_consecutive": [same, expected]},
                  f, ensure_ascii=False, indent=1)
    print(f"\nGuardado: {a.out}/train_mosaic.csv y {a.out}/adjacency_summary.json")


if __name__ == "__main__":
    main()
