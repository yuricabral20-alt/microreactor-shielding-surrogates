import csv, math, sys, itertools
B = sys.argv[1]
doe = {r["id"]: r for r in csv.DictReader(open(B + "/05_Codigo_Rev00/doe/doe_rev00.csv"))}
hd = {r["id"]: r for r in csv.DictReader(open(B + "/03_OpenMC/trabalho/rev00/campanha/hstar10_refinado_poster_2026-11-15.csv"))}
def val(i, k):
    h = hd.get(i)
    if not h or h[f"det_{k}_log10_Hstar"] in ("", "nan"): return None
    y = float(h[f"det_{k}_log10_Hstar"]); s = float(h[f"det_{k}_dp_log10_Hstar"]); rsd = float(h[f"det_{k}_rsd_Hstar"])
    return y, s, rsd
print("Pontos de desenvolvimento p-a-c citados (radial e axial: log10 H*, RSD):")
for i in ("17","32","54","99","103","104","106","126","134","137","53","92","127","179"):
    r = val(i, "r"); e = val(i, "e"); d = doe[i]
    print(f"  id {i:>3} T_r={float(d['T_r']):6.1f} T_e={float(d['T_e']):6.1f} | radial {r[0]:+.2f} (RSD {r[2]:.0%}) | axial {e[0]:+.2f} (RSD {e[2]:.0%})")
print("\nViolações de monotonia no desenvolvimento (mesma ordem; A >= B em todas as 3 espessuras da direção, e dose de A > dose de B):")
for ordem in sorted({d["ordem_nome"] for d in doe.values()}):
    ids = [i for i, d in doe.items() if d["conjunto"] == "desenv" and d["ordem_nome"] == ordem]
    for k, nome in (("r", "radial"), ("e", "axial")):
        pares = viol = viol2s = 0; maior = 0.0
        for a, b in itertools.permutations(ids, 2):
            va, vb = val(a, k), val(b, k)
            if not va or not vb: continue
            ta = [float(doe[a][f"t_{m}_{k}"]) for m in "cap"]; tb = [float(doe[b][f"t_{m}_{k}"]) for m in "cap"]
            if all(x >= y for x, y in zip(ta, tb)) and sum(ta) > sum(tb) + 5:
                pares += 1
                dlt = va[0] - vb[0]
                if dlt > 0:
                    viol += 1; maior = max(maior, dlt)
                    if dlt > 2 * math.hypot(va[1], vb[1]): viol2s += 1
        print(f"  {ordem} {nome:6s}: pares dominantes {pares:3d} | dose maior no mais espesso {viol:3d} | acima de 2 sigma {viol2s:3d} | maior excesso {maior:.2f} em log10")
