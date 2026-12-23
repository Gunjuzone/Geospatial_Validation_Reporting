import json,sys
for c in sys.argv[1:]:
    f=json.load(open(f"outputs/runs/final_{c}/result.json")); print("\n=====",c,f["sites"],f["regions"],"kept",round(f["sobol"]["lowest_share_kept"],3),f["sobol"]["outside_histogram"])
    for l,v in f["table"].items(): print(l,"share %.3f"%v["share_of_valid_cells"],{p:[round(v[p][k],2) for k in("mean_error","rmse","nmad","mae")] for p in("gem11","glo30")},{k:[round(x,2) for x in [g["value"],*g["ci95"]]] for k,g in f["gaps"][l].items() if "gap" in k})
    for n,s in f["sobol"].items():
        if isinstance(s,dict) and "sd" in s: print("%-34s base %.2f sd %.3f range %.2f..%.2f flips %.0f%%"%(n,s["baseline"],s["sd"],*s["range"],100*s["sign_differs"]),{k:round(v,2) for k,v in s["first"].items()})
    print("practice",{k:round(v,2) for k,v in f["sobol"]["rmse gap, practice weights"]["first"].items()}, "se rmse gap %.3f, me gap %.3f"%(f["gaps"]["all"]["rmse_gap"]["se"],f["gaps"]["all"]["abs_mean_error_gap"]["se"]))
    for key,r in f["ranges"].items():
        print("%-18s"%key,"count %.3f"%r["counting blocks as evidence"]," ".join("%s %.1f/%.2f/%.2f"%({"spatial, ordinary":"spat-o","plain block":"plain"}.get(n,n),100*q["coverage"],q["half_width"],q["interval_score"]) for n,q in r["all"].items()),"| transfer flat %.0f (%.0f-%.0f) steep %.0f (%.0f-%.0f)"%tuple(100*x for t in("flattest third","steepest third") for x in[r[t]["transfer"]["coverage"],*r[t]["transfer"]["coverage_95"]]),"slopes",[round(x,1) for x in r["mean slope of thirds"]])
    for key,r in f["few_regions"].items(): print(key,r["transfer catches"],{k:round(v["transfer"]["half_width"],2) for k,v in r["curve"].items()})
