"""
PriceCatcher analysis with a broadcast (map-side) join.

Input  : price records    date,premise_code,item_code,price
Lookups: /opt/app/lookup_item.txt     (.csv also accepted) item_code -> item, unit, category ...
         /opt/app/lookup_premise.txt  (.csv also accepted) premise_code -> premise, type, state ...

MAP    : each record is joined with the lookups in memory (broadcast variables)
         and emits TWO key/value pairs:
             (("I", item_code, state), (price, 1))      -> price per item per state
             (("P", premise_code, ""),  (price, 1))     -> records per premise
REDUCE : reduceByKey sums prices and counts for every key (one shuffle)
FINAL  : on the driver (small result, ~17k keys) derive the report tables:
             1. Top 10 categories by number of price records
             2. Top 10 premises by number of price records
             3. Average price per state for ONE item (default item_code 1)
             4. Average price per category and state, items sold per 1kg only

Usage:
    spark-submit price_report.py <input_paths> <min_partitions> <tag> [save|nosave] [focus_item_code]

    input_paths     one path, or several separated by commas
    min_partitions  minimum number of input splits (e.g. 16)
    tag             label for the run / output file names
    save|nosave     write the report tables to /results (default: save)
    focus_item_code item for table 3 (default 1 = AYAM BERSIH - STANDARD)
"""
import csv
import sys
import time
from collections import defaultdict
from pyspark.sql import SparkSession

path = sys.argv[1]
min_parts = int(sys.argv[2]) if len(sys.argv) > 2 else 8
tag = sys.argv[3] if len(sys.argv) > 3 else "run"
save = (sys.argv[4] != "nosave") if len(sys.argv) > 4 else True
focus_item = sys.argv[5] if len(sys.argv) > 5 else "1"

import os


def find_lookup(name):
    """Accept lookup_<name>.txt or .csv in /data."""
    for ext in (".txt", ".csv"):
        p = f"/opt/app/{name}{ext}"
        if os.path.exists(p):
            return p
    sys.exit(f"ERROR: /opt/app/{name}.txt (or .csv) not found. Put it in the data/ folder.")


ITEM_LOOKUP = find_lookup("lookup_item")
PREMISE_LOOKUP = find_lookup("lookup_premise")

# ---------------------------------------------------------------- lookups ----
# Small tables (797 items, 3,933 premises): read on the driver, then broadcast.
item_cat, item_name, item_unit = {}, {}, {}
with open(ITEM_LOOKUP, newline="", encoding="utf-8-sig") as f:
    for r in csv.DictReader(f):
        code = r["item_code"].strip()
        cat = (r.get("item_category") or "").strip()
        if code == "-1" or not cat:            # unknown item placeholder / no category
            continue
        item_cat[code] = cat
        item_name[code] = (r.get("item") or "").strip()
        item_unit[code] = (r.get("unit") or "").strip()

prem_state, prem_info = {}, {}
with open(PREMISE_LOOKUP, newline="", encoding="utf-8-sig") as f:
    for r in csv.DictReader(f):
        code = r["premise_code"].strip()
        state = (r.get("state") or "").strip()
        if code == "-1" or not state:          # unknown premise placeholder / no state
            continue
        prem_state[code] = state
        prem_info[code] = ((r.get("premise") or "").strip(),
                           (r.get("premise_type") or "").strip(),   # strips 'Pasar Basah '
                           state)

spark = SparkSession.builder.appName(f"PriceReport-{tag}").getOrCreate()
sc = spark.sparkContext
b_cat = sc.broadcast(item_cat)        # item_code    -> category
b_state = sc.broadcast(prem_state)    # premise_code -> state

bad_rows = sc.accumulator(0)          # malformed line or price <= 0
unmapped = sc.accumulator(0)          # item or premise not found in the lookups


# -------------------------------------------------------------------- map ----
def to_pairs(line):
    """MAP step with broadcast join: one record -> two keyed pairs."""
    f = line.split(",")
    try:
        premise, item, price = f[1], f[2], float(f[3])
        if price <= 0:
            bad_rows.add(1)
            return []
    except (ValueError, IndexError):
        bad_rows.add(1)
        return []
    if item not in b_cat.value or premise not in b_state.value:
        unmapped.add(1)
        return []
    state = b_state.value[premise]
    v = (price, 1)
    return [(("I", item, state), v), (("P", premise, ""), v)]


# ------------------------------------------------- the timed distributed part -
start = time.time()

lines = sc.textFile(path, minPartitions=min_parts)
lines = lines.filter(lambda l: not l.startswith("date"))        # skip header(s)
pairs = lines.flatMap(to_pairs)                                  # MAP (+ join)
totals = pairs.reduceByKey(lambda a, b: (a[0] + b[0], a[1] + b[1]))   # REDUCE
result = totals.collect()                                        # action

elapsed = time.time() - start

# ------------------------------------------------ final tables (driver side) -
cat_records = defaultdict(int)                 # category -> number of records
state_item = {}                                # (item, state) -> (sum, n)
prem_records = {}                              # premise -> n
for (kind, a, b), (s, n) in result:
    if kind == "I":
        cat_records[item_cat[a]] += n
        state_item[(a, b)] = (s, n)
    else:
        prem_records[a] = n

total_records = sum(cat_records.values())
top_cats = sorted(cat_records.items(), key=lambda kv: -kv[1])[:10]
top_prems = sorted(prem_records.items(), key=lambda kv: -kv[1])[:10]

# 3) one item, average price per state
focus_rows = sorted(
    ((st, s / n, n) for (it, st), (s, n) in state_item.items() if it == focus_item),
    key=lambda r: r[1])

# 4) category x state average price, only items sold per 1kg
cs = defaultdict(lambda: [0.0, 0])
for (it, st), (s, n) in state_item.items():
    if item_unit.get(it) == "1kg":
        c = cs[(item_cat[it], st)]
        c[0] += s
        c[1] += n
cat_state_rows = sorted((c, st, v[0] / v[1], v[1]) for (c, st), v in cs.items())

# --------------------------------------------------------------- print / save -
print(f"RESULT keys={len(result)} records={total_records} "
      f"top_cat_records={top_cats[0][1] if top_cats else 0} "
      f"bad_rows={bad_rows.value} unmapped={unmapped.value}")
print(f"TIME={elapsed:.2f}")
print(f"MASTER={sc.master} CORES={sc.defaultParallelism} PARTITIONS={lines.getNumPartitions()}")

if save:
    print("\nTOP 10 CATEGORIES BY RECORDS")
    for c, n in top_cats:
        print(f"  {c:35s} {n:>10,}")
    print("\nTOP 10 PREMISES BY RECORDS")
    for p, n in top_prems:
        name, ptype, st = prem_info[p]
        print(f"  {name[:38]:38s} {st:18s} {n:>9,}")
    print(f"\nAVG PRICE PER STATE: item {focus_item} ({item_name.get(focus_item, '?')}, "
          f"{item_unit.get(focus_item, '?')})")
    for st, avg, n in focus_rows:
        print(f"  {st:20s} RM {avg:8.2f}  ({n:,} records)")

    def write(name, header, rows):
        with open(f"/opt/app/results/{tag}_{name}.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(header)
            w.writerows(rows)

    write("top10_categories", ["category", "records"], top_cats)
    write("top10_premises", ["premise_code", "premise", "type", "state", "records"],
          [(p, *prem_info[p], n) for p, n in top_prems])
    write("avg_price_by_state_item" + focus_item,
          ["state", "avg_price_rm", "records"],
          [(st, f"{avg:.4f}", n) for st, avg, n in focus_rows])
    write("avg_price_category_state_1kg",
          ["category", "state", "avg_price_rm", "records"],
          [(c, st, f"{avg:.4f}", n) for c, st, avg, n in cat_state_rows])
    print(f"\nSaved 4 tables to /results/{tag}_*.csv")

spark.stop()