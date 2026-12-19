import numpy as np, json, re
import openpyxl

OUT = "/private/tmp/claude-501/s/226128063520/scratchpad"

# 1) rebuild trend base-code set from compendium
path = "/Users/mrved/Desktop/ILSA Datasets for LLM Extraction/PISA Datasets/PISA 2022 Data/PISA2022_FinalRelease_Compendia_18thJune24_cog/pisa2022_ms_cog_overall_math_compendium.xlsx"
wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
sheets = wb.sheetnames[1:]
pm_sheets = [s for s in sheets if s.startswith('PM') or s.startswith('PR')]
cm_sheets = [s for s in sheets if not (s.startswith('PM') or s.startswith('PR'))]

def base_code(name):
    m = re.match(r'^[CDP][MR]A?(\d{2,4}Q\d{2}|\d{2,4}P\w+)', name)
    return m.group(0)[2:] if m else None

pm_bases = set(filter(None, (base_code(s) for s in pm_sheets)))
trend_bases = set()
for s in cm_sheets:
    b = base_code(s)
    if b and b in pm_bases:
        trend_bases.add(b)
print("Candidate TREND math item base codes (have PM/paper counterpart):", len(trend_bases), flush=True)

# 2) map to our TT column names (format e.g. CM033Q01TT, DM474Q02TT, CMA133Q01TT)
with open(f"{OUT}/tt_cols_order.json") as f:
    tt_cols = json.load(f)

def tt_base(name):
    m = re.match(r'^[CD]MA?(\d{2,4}Q\d{2})TT$', name)
    return m.group(1) if m else None

trend_tt_idx = [i for i, c in enumerate(tt_cols) if tt_base(c) in trend_bases]
new_tt_idx = [i for i, c in enumerate(tt_cols) if tt_base(c) is not None and tt_base(c) not in trend_bases]
other_tt_idx = [i for i, c in enumerate(tt_cols) if tt_base(c) is None]  # reading/science/CT/FL items (not math)

print(f"TT columns matched as TREND math: {len(trend_tt_idx)}", flush=True)
print(f"TT columns matched as NEW math: {len(new_tt_idx)}", flush=True)
print(f"TT columns NOT math (reading/science/CT/FL, unclassified here): {len(other_tt_idx)}", flush=True)

np.save(f"{OUT}/trend_tt_idx.npy", np.array(trend_tt_idx))
with open(f"{OUT}/trend_tt_names.json", "w") as f:
    json.dump([tt_cols[i] for i in trend_tt_idx], f)

# 3) density check on full population
tt_full = np.load(f"{OUT}/tt_masked_keep.npy")
sub_trend = tt_full[:, trend_tt_idx]
miss_rate = np.isnan(sub_trend).mean(axis=1)
valid_counts = (~np.isnan(sub_trend)).sum(axis=1)
print(f"\nTREND subset ({len(trend_tt_idx)} items) per-student missing rate: mean={miss_rate.mean():.3f} median={np.median(miss_rate):.3f}", flush=True)
print(f"Valid items per student (trend subset): min={valid_counts.min()} median={np.median(valid_counts):.0f} max={valid_counts.max()}", flush=True)
print(f"Students with >=5 valid trend items: {(valid_counts>=5).sum()} / {len(valid_counts)}", flush=True)
