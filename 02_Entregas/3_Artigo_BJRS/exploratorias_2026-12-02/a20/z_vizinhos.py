import csv, math, sys
B = sys.argv[1]
c18 = {r["id"]: r for r in csv.DictReader(open(B + "/05_Codigo_Rev00/analise_artigo/confirmacoes_18.csv"))}
H = {r["id"]: r for r in csv.DictReader(open("/home/claude/a20/hstar10_conf_nuvem.csv"))}
doe = list(csv.DictReader(open(B + "/05_Codigo_Rev00/doe/doe_rev00.csv")))
hd = {r["id"]: r for r in csv.DictReader(open(B + "/03_OpenMC/trabalho/rev00/campanha/hstar10_refinado_poster_2026-11-15.csv"))}
dev = [r for r in doe if r["conjunto"] == "desenv" and r["ordem_nome"] == "p-a-c"]
print(f"Desenvolvimento p-a-c: {len(dev)} configurações")
print("\nz = (y_MC - mu)/sqrt(sig_GP^2 + sig_MC^2), sig_MC = RSD/ln10 (regra congelada)")
for i in sorted(H):
    c, h = c18[i], H[i]
    for det, k in (("radial", "r"), ("axial", "e")):
        y = float(h[f"det_{k}_log10_Hstar"]); rsd = float(h[f"det_{k}_rsd_Hstar"]); smc = rsd / math.log(10)
        mu = float(c[f"mu_det_{k}"]); sg = float(c[f"sigma_det_{k}"])
        z = (y - mu) / math.hypot(sg, smc)
        lim = mu + 1.645 * sg
        print(f"{i} {c['repr']:8s} k={c['k_sigma']:5s} {det:6s} mu={mu:+.3f} sigGP={sg:.3f} mu+1,645sig={lim:+.3f} | OpenMC log10 H*={y:+.3f} (RSD {rsd:.0%}, sigMC {smc:.3f}) | erro y-mu={y-mu:+.3f} z={z:+.2f} | fator acima da meta={10**(y+1):.1f}")
print("\nConfigurações de desenvolvimento p-a-c que DOMINAM o projeto (todas as 3 espessuras da direção >= as do projeto):")
for i in sorted(H):
    c = c18[i]
    for det, k in (("radial", "r"), ("axial", "e")):
        alvo = [float(c[f"t_{m}_{k}"]) for m in "pac"]
        dom = []
        for r in dev:
            t = [float(r[f"t_{m}_{k}"]) for m in "pac"]
            if all(a >= b - 1e-9 for a, b in zip(t, alvo)) and r["id"] in hd and hd[r["id"]][f"det_{k}_log10_Hstar"] not in ("", "nan"):
                dom.append((r["id"], [round(x, 1) for x in t], round(float(hd[r["id"]][f"det_{k}_log10_Hstar"]), 2)))
        print(f"{i} {det}: projeto {[round(x,1) for x in alvo]} -> {len(dom)} dominantes; log10 H* observados: {[d[2] for d in dom]}")
        for d in dom[:6]: print("      id", d[0], "espessuras p,a,c", d[1], "log10 H*", d[2])
