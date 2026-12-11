import pandas as pd
import matplotlib.pyplot as plt

runs = [(5, "run5.csv"), (10, "run10.csv"), (20, "run20.csv")]
rows = []
for users, f in runs:
    d = pd.read_csv(f)
    d["ok"] = (d["success"].astype(str).str.lower() == "true") & (d["elapsed"] <= 1500)
    for t in ["T1", "T2", "T3"]:
        g = d[d.label == t]
        n = len(g)
        x = int(g.ok.sum())
        p = x / n
        A = p * (1 - p) / n + 0.6765 / n ** 2
        L = (p + 1.353 / n - 1.645 * A ** 0.5) / (1 + 2.706 / n)
        rows.append(dict(users=users, test=t, n=n, x=x, fail=n - x,
                         L=L, avg=g.elapsed.mean(), max=g.elapsed.max()))
res = pd.DataFrame(rows)
print(res.round(3).to_string(index=False))

# Plot 1: L per test, with the 0.90 acceptance line
ax = res.pivot(index="users", columns="test", values="L").plot(kind="bar")
ax.axhline(0.90, color="red", linestyle="--", label="0.90 threshold")
ax.set_ylim(0, 1.05)
ax.set_xlabel("Users")
ax.set_ylabel("L (lower bound of success rate)")
ax.set_title("L per test vs the 0.90 acceptance line")
ax.legend()
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("plot_L.png", dpi=200)
plt.close()

# Plot 2: pass and fail counts per test
labels = [f"{r.users}u {r.test}" for r in res.itertuples()]
plt.figure(figsize=(10, 5))
plt.bar(labels, res.x, color="green", label="Pass (x)")
plt.bar(labels, res.fail, bottom=res.x, color="red", label="Fail")
plt.ylabel("Executions")
plt.title("Pass and fail count per test")
plt.xticks(rotation=45)
plt.legend()
plt.tight_layout()
plt.savefig("plot_pass_fail.png", dpi=200)
plt.close()

# Plot 3: average response time, with the 1500 ms limit
ax = res.pivot(index="users", columns="test", values="avg").plot(kind="bar")
ax.axhline(1500, color="red", linestyle="--", label="1500 ms limit")
ax.set_xlabel("Users")
ax.set_ylabel("Average response time (ms)")
ax.set_title("Average response time per test")
ax.legend()
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("plot_response_time.png", dpi=200)
plt.close()