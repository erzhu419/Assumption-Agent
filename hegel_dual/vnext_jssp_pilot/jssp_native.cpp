// Single-worker JSSP heuristics. Operation j*M+k is the kth operation of job j.
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <ctime>
#include <numeric>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {
using Row = std::vector<int>;
using Orders = std::vector<Row>;
using Random = std::mt19937_64;

struct Timeout {};

struct Budget {
    double deadline;

    static double cpu() {
        timespec t{};
        if (clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &t) != 0)
            throw std::runtime_error("process clock failed");
        return t.tv_sec + t.tv_nsec * 1e-9;
    }

    explicit Budget(double seconds) : deadline(cpu() + seconds) {}
    void check() const {
        if (cpu() >= deadline) throw Timeout{};
    }
};

struct Problem {
    int jobs, machines, n, horizon;
    const int *machine, *p;
    Orders by_machine;

    Problem(int j, int m, const int *routes, const int *durations, int h)
        : jobs(j), machines(m), n(j*m), horizon(h), machine(routes),
          p(durations), by_machine(m) {
        Row seen(m, -1);
        int64_t total = 0;
        for (int u = 0; u < n; ++u) {
            int a = machine[u];
            if (a < 0 || a >= m || seen[a] == u/m || p[u] <= 0)
                throw std::invalid_argument("invalid job");
            seen[a] = u/m;
            by_machine[a].push_back(u);
            total += p[u];
        }
        if (total > INT_MAX/8) throw std::overflow_error("duration sum");
    }

    int prev(int u) const { return u % machines == 0 ? -1 : u-1; }
    int next(int u) const { return (u+1) % machines == 0 ? -1 : u+1; }
};

// Empty rows represent machines whose disjunctive arcs are still undecided.
struct Graph {
    const Problem &d;
    Row head, tail, pred, succ, pos, degree, topo;
    int makespan = 0, terminal = -1;

    explicit Graph(const Problem &data)
        : d(data), head(d.n), tail(d.n), pred(d.n), succ(d.n), pos(d.n),
          degree(d.n), topo(d.n) {}

    int end(int u) const { return u < 0 ? 0 : head[u] + d.p[u]; }
    int span(int u) const { return u < 0 ? 0 : d.p[u] + tail[u]; }

    bool evaluate(const Orders &orders) {
        std::fill(pred.begin(), pred.end(), -1);
        std::fill(succ.begin(), succ.end(), -1);
        for (const Row &order : orders) {
            int last = -1, i = 0;
            for (int u : order) {
                pos[u] = i++;
                pred[u] = last;
                if (last >= 0) succ[last] = u;
                last = u;
            }
        }
        int count = 0;
        for (int u = 0; u < d.n; ++u) {
            degree[u] = (d.prev(u) >= 0) + (pred[u] >= 0);
            if (!degree[u]) topo[count++] = u;
        }
        makespan = 0;
        for (int i = 0; i < count; ++i) {
            int u = topo[i];
            head[u] = std::max(end(d.prev(u)), end(pred[u]));
            if (end(u) > makespan) {
                makespan = end(u);
                terminal = u;
            }
            for (int v : {d.next(u), succ[u]})
                if (v >= 0 && --degree[v] == 0) topo[count++] = v;
        }
        if (count != d.n) return false;
        for (int i = d.n-1; i >= 0; --i) {
            int u = topo[i];
            tail[u] = std::max(span(d.next(u)), span(succ[u]));
        }
        return true;
    }

    // Indirect precedences through other machines can invalidate a relaxed
    // Carlier order. Drain all ready off-machine work before choosing the
    // highest-ranked eligible operation on the new machine.
    Row repair(int m, const Row &preference) {
        Row ready, result;
        auto enqueue = [&](int u) {
            if (!degree[u] && d.machine[u] != m) ready.push_back(u);
        };
        for (int u = 0; u < d.n; ++u) {
            degree[u] = (d.prev(u) >= 0) + (pred[u] >= 0);
            enqueue(u);
        }
        auto visit = [&](int u) {
            degree[u] = -1;
            for (int v : {d.next(u), succ[u]}) {
                if (v < 0) continue;
                --degree[v];
                enqueue(v);
            }
        };
        for (int i = 0; i < d.jobs; ++i) {
            while (!ready.empty()) {
                int u = ready.back();
                ready.pop_back();
                visit(u);
            }
            auto it = std::find_if(preference.begin(), preference.end(),
                                   [&](int u) { return !degree[u]; });
            if (it == preference.end()) throw std::logic_error("cyclic partial graph");
            result.push_back(*it);
            visit(*it);
        }
        return result;
    }
};

struct Sequence {
    int cost = INT_MAX;
    Row order;
};

// Exact 1|r_j,q_j|C_max (delivery completion). The other machine rows are
// fixed while this subproblem is solved. A deadline aborts the whole search,
// so no incomplete branch-and-bound result is treated as an optimum.
class Carlier {
    struct Task { int r, p, q, op; };
    const Graph &graph;
    const Budget &budget;
    std::vector<Task> tasks;
    Sequence best;

    // Nonpreemptive Schrage records an order and its last critical job b.
    // Jackson's preemptive relaxation reconsiders the largest available q
    // at each release event, yielding a lower bound for either child.
    int schrage(Row *order = nullptr, int *b = nullptr) const {
        Row remaining;
        for (const auto &t : tasks) remaining.push_back(t.p);
        int n = static_cast<int>(tasks.size()), time = 0, value = 0;
        for (int left = n; left > 0;) {
            int chosen = -1, release = INT_MAX;
            for (int i = 0; i < n; ++i) {
                if (!remaining[i]) continue;
                if (tasks[i].r > time) release = std::min(release, tasks[i].r);
                else if (chosen < 0 || tasks[i].q > tasks[chosen].q) chosen = i;
            }
            if (chosen < 0) {
                time = release;
                continue;
            }
            int length = order ? remaining[chosen] : std::min(remaining[chosen], release-time);
            time += length;
            remaining[chosen] -= length;
            if (remaining[chosen]) continue;
            if (order) order->push_back(chosen);
            if (time + tasks[chosen].q >= value) {
                value = time + tasks[chosen].q;
                if (b) *b = n-left;
            }
            --left;
        }
        return value;
    }

    void search() {
        budget.check();
        Row order;
        int b = -1;
        int upper = schrage(&order, &b);
        // Evaluate incumbents with the original releases and delivery times.
        int time = 0, cost = 0;
        for (int i : order) {
            const auto &t = tasks[i];
            time = std::max(time, graph.head[t.op]) + t.p;
            cost = std::max(cost, time + graph.tail[t.op]);
        }
        if (cost < best.cost) {
            best.cost = cost;
            best.order.clear();
            for (int i : order) best.order.push_back(tasks[i].op);
        }
        int a = b, sum = 0, qb = tasks[order[b]].q;
        for (int i = b; i >= 0; --i) {
            const auto &t = tasks[order[i]];
            sum += t.p;
            if (t.r + sum + qb == upper) a = i;
        }
        int c = b-1;
        while (c >= a && tasks[order[c]].q >= qb) --c;
        if (c < a) return;

        // K = (c,b]. Any improving schedule places c before or after K.
        int r = INT_MAX, p = 0, q = INT_MAX;
        for (int i = c+1; i <= b; ++i) {
            const auto &t = tasks[order[i]];
            r = std::min(r, t.r);
            p += t.p;
            q = std::min(q, t.q);
        }
        auto &pivot = tasks[order[c]];
        int lower = std::max(r + p + q, std::min(r, pivot.r) + p + pivot.p +
                                            std::min(q, pivot.q));
        if (lower >= best.cost) return;
        auto branch = [&](int &field, int bound) {
            int old = field;
            field = std::max(old, bound);
            if (field > old && schrage() < best.cost) search();
            field = old;
        };
        branch(pivot.r, r + p);
        branch(pivot.q, q + p);
    }

public:
    Carlier(const Graph &g, const Budget &clock) : graph(g), budget(clock) {}

    Sequence solve(int m, Random *rng) {
        for (int u : graph.d.by_machine[m])
            tasks.push_back({graph.head[u], graph.d.p[u], graph.tail[u], u});
        if (rng) std::shuffle(tasks.begin(), tasks.end(), *rng);
        search();
        return std::move(best);
    }
};

constexpr int restart_slack(int high, int pass) {
    return static_cast<int>((static_cast<int64_t>(high) * (1 + pass % 5)) / 100);
}
static_assert(restart_slack(99, 2) == 2);
static_assert(restart_slack(2000000000, 4) == 100000000);

class Search {
    const Problem &d;
    const Budget &budget;
    Random rng;
    Graph graph;
    Orders orders, elite;
    int best = INT_MAX;
    int *starts_out, *orders_out;

    bool record(const Graph &g) {
        if (g.makespan < best) {
            best = g.makespan;
            elite = orders;
            std::copy(g.head.begin(), g.head.end(), starts_out);
            for (int m = 0; m < d.machines; ++m)
                std::copy(orders[m].begin(), orders[m].end(), orders_out + m*d.jobs);
        }
        return best <= d.horizon;
    }

    void evaluate() {
        if (!graph.evaluate(orders)) throw std::logic_error("infeasible machine order");
    }

    void install(int m, Row proposal) {
        orders[m] = std::move(proposal);
        if (!graph.evaluate(orders)) {
            proposal.swap(orders[m]);
            orders[m].clear();
            evaluate();
            orders[m] = graph.repair(m, proposal);
            evaluate();
        }
    }

    void shifting_bottleneck() {
        for (int pass = 0;; ++pass) {
            Random *ties = pass ? &rng : nullptr;
            orders.assign(d.machines, {});
            evaluate();
            Row fixed;
            for (int step = 0; step < d.machines; ++step) {
                std::vector<Sequence> candidates(d.machines);
                int winner = -1;
                for (int m = 0; m < d.machines; ++m) {
                    if (!orders[m].empty()) continue;
                    candidates[m] = Carlier(graph, budget).solve(m, ties);
                    if (winner < 0 || candidates[m].cost > candidates[winner].cost)
                        winner = m;
                }
                if (pass) {
                    // On restarts sample near ties within 1-5% of the maximum.
                    int high = candidates[winner].cost;
                    int slack = restart_slack(high, pass);
                    Row near;
                    for (int m = 0; m < d.machines; ++m)
                        if (orders[m].empty() && candidates[m].cost >= high-slack)
                            near.push_back(m);
                    winner = near[rng() % near.size()];
                    std::shuffle(fixed.begin(), fixed.end(), rng);
                }
                install(winner, std::move(candidates[winner].order));
                bool full = step+1 == d.machines;
                if (full && record(graph)) return;

                // Remove each old row in turn and recompute its heads and
                // tails. Keep a change only if the actual DAG does not worsen.
                for (int m : fixed) {
                    int before = graph.makespan;
                    Row old;
                    old.swap(orders[m]);
                    evaluate();
                    install(m, Carlier(graph, budget).solve(m, ties).order);
                    if (graph.makespan > before) {
                        orders[m].swap(old);
                        evaluate();
                    }
                    if (full && record(graph)) return;
                }
                fixed.push_back(winner);
            }
        }
    }

    // Giffler-Thompson conflict sets yield active schedules. The priorities
    // are MWKR, SPT, LPT, MOPNR, earliest completion, then random dispatch.
    void dispatch(int rule) {
        orders.assign(d.machines, {});
        Row next(d.jobs), ready(d.jobs), free(d.machines), work(d.jobs);
        for (int u = 0; u < d.n; ++u) work[u/d.machines] += d.p[u];
        for (int i = 0; i < d.n; ++i) {
            int earliest = INT_MAX, m = -1;
            for (int j = 0; j < d.jobs; ++j) {
                if (next[j] == d.machines) continue;
                int u = j*d.machines + next[j], a = d.machine[u];
                int finish = std::max(ready[j], free[a]) + d.p[u];
                // One eligible operation per job, in ascending job order.
                if (finish < earliest || (finish == earliest && a < m)) {
                    earliest = finish;
                    m = a;
                }
            }
            int chosen = -1;
            std::pair<int, int> priority;
            for (int j = 0; j < d.jobs; ++j) {
                if (next[j] == d.machines) continue;
                int u = j*d.machines + next[j];
                int start = std::max(ready[j], free[m]);
                if (d.machine[u] != m || start >= earliest) continue;
                int score;
                switch (rule) {
                    case 0: score = -work[j]; break;
                    case 1: score = d.p[u]; break;
                    case 2: score = -d.p[u]; break;
                    case 3: score = next[j]; break;
                    case 4: score = start+d.p[u]; break;
                    default: score = static_cast<int>(rng() & INT_MAX);
                }
                if (chosen < 0 || std::make_pair(score, start) < priority) {
                    chosen = j;
                    priority = {score, start};
                }
            }
            int u = chosen*d.machines + next[chosen]++;
            orders[m].push_back(u);
            ready[chosen] = free[m] = std::max(ready[chosen], free[m]) + d.p[u];
            work[chosen] -= d.p[u];
        }
    }

    // For ...a,u,v,b... use the unchanged external job paths and the
    // surrounding machine paths to bound ...a,v,u,b... (Taillard).
    int lower_bound(int u, int v) const {
        int rv = std::max(graph.end(graph.pred[u]), graph.end(d.prev(v)));
        int ru = std::max(rv + d.p[v], graph.end(d.prev(u)));
        int qu = std::max(graph.span(graph.succ[v]), graph.span(d.next(u)));
        int qv = std::max(qu + d.p[u], graph.span(d.next(v)));
        return std::max(rv+d.p[v]+qv, ru+d.p[u]+qu);
    }

    struct Move {
        int u, v, bound;
        uint64_t tie;
    };

    void neighborhood(std::vector<Move> &moves, Row &path, bool diversify) {
        moves.clear();
        path.clear();
        auto add = [&](int u) {
            int v = graph.succ[u];
            moves.push_back({u, v, lower_bound(u, v), rng()});
        };
        if (!diversify) {
            // Backtrack one longest path, varying ties between critical arcs.
            for (int u = graph.terminal; u >= 0;) {
                path.push_back(u);
                int a = d.prev(u), b = graph.pred[u];
                if (graph.end(a) == graph.end(b)) u = rng() % 2 ? a : b;
                else u = graph.end(a) > graph.end(b) ? a : b;
            }
            std::reverse(path.begin(), path.end());
            int n = static_cast<int>(path.size());
            for (int a = 0, b; a < n; a = b) {
                b = a+1;
                while (b < n && graph.succ[path[b-1]] == path[b]) ++b;
                if (b-a < 2) continue;
                // N5 excludes the first pair of the first block and the
                // last pair of the last block. Emit a two-op block once.
                if (a > 0) add(path[a]);
                if (b < n && (a == 0 || b-a > 2)) add(path[b-2]);
            }
        }
        if (moves.empty()) {
            // Include adjacent arcs on any critical path.
            for (int u = 0; u < d.n; ++u) {
                int v = graph.succ[u];
                if (v >= 0 && graph.end(u) + graph.span(v) == graph.makespan) add(u);
            }
        }
    }

    void flip(int u) {
        Row &row = orders[d.machine[u]];
        int i = graph.pos[u];
        std::swap(row[i], row[i+1]);
    }

    void tabu(const int *initial) {
        Graph trial(d);
        std::vector<Move> moves;
        Row path;
        // A machine has exactly one operation per job. Index each directed
        // arc by its source operation and the job of its destination.
        Row forbidden(static_cast<size_t>(d.n)*d.jobs);
        auto arc = [&](int u, int v) { return static_cast<size_t>(u)*d.jobs + v/d.machines; };
        if (initial) {
            Row seen(d.n);
            for (int m = 0; m < d.machines; ++m) {
                for (int i = 0; i < d.jobs; ++i) {
                    int u = initial[m*d.jobs+i];
                    if (u < 0 || u >= d.n || d.machine[u] != m || seen[u]++)
                        throw std::invalid_argument("invalid incumbent");
                    orders[m].push_back(u);
                }
            }
        }
        for (int restart = initial ? -1 : 0;; ++restart) {
            budget.check();
            bool intensify = restart >= 5 && restart % 2 == 0;
            if (intensify) orders = elite;
            else if (restart >= 0) dispatch(restart);
            evaluate();
            if (record(graph)) return;
            std::fill(forbidden.begin(), forbidden.end(), 0);
            int kicks = intensify ? 3 + rng() % 8 : 0;
            int local_best = graph.makespan, stale = 0;
            for (int iteration = 1; stale < 300; ++iteration) {
                budget.check();
                bool perturb = iteration <= kicks;
                neighborhood(moves, path, perturb);
                if (perturb) std::shuffle(moves.begin(), moves.end(), rng);
                else std::sort(moves.begin(), moves.end(), [](const Move &a, const Move &b) {
                    return a.bound == b.bound ? a.tie < b.tie : a.bound < b.bound;
                });
                int chosen = -1, value = INT_MAX;
                for (const Move &move : moves) {
                    int u = move.u, v = move.v;
                    if (!perturb && move.bound >= value) break;
                    bool banned = forbidden[arc(v,u)] > iteration;
                    if (banned && move.bound >= best) continue;
                    flip(u);
                    if (trial.evaluate(orders) && trial.makespan < value &&
                        (!banned || trial.makespan < best)) {
                        if (trial.makespan <= d.horizon) {
                            record(trial);
                            return;
                        }
                        chosen = u;
                        value = trial.makespan;
                    }
                    flip(u);
                    if (perturb && chosen >= 0) break;
                }
                if (chosen < 0) break;
                // Forbid restoring the removed arc for the next 5-11 moves.
                forbidden[arc(chosen, graph.succ[chosen])] = iteration + 6 + rng() % 7;
                flip(chosen);
                evaluate();
                if (record(graph)) return;
                stale = graph.makespan < local_best ? 0 : stale+1;
                local_best = std::min(local_best, graph.makespan);
            }
        }
    }

public:
    Search(const Problem &data, const Budget &clock, uint64_t seed,
           int *starts, int *sequences)
        : d(data), budget(clock), rng(seed), graph(d), orders(d.machines),
          starts_out(starts), orders_out(sequences) {}

    int run(bool sbp, const int *initial) {
        try {
            if (sbp) shifting_bottleneck();
            else tabu(initial);
        } catch (const Timeout &) {
            // A partial graph is never exported.
        }
        return best == INT_MAX ? 0 : best;
    }
};

int solve(bool sbp, int j, int m, const int *machines, const int *durations,
          int horizon, double seconds, uint64_t seed, const int *initial,
          int *starts, int *orders) noexcept {
    try {
        Budget budget(seconds);
        if (j < 1 || m < 1 || j > INT_MAX/m || !machines || !durations ||
            !starts || !orders || !std::isfinite(seconds)) return -1;
        Problem d(j, m, machines, durations, horizon);
        return Search(d, budget, seed, starts, orders).run(sbp, initial);
    } catch (...) {
        return -1;
    }
}
}  // namespace

// Return the best complete makespan (possibly above H), 0 for no complete
// incumbent, or -1 on an error. Orders contain machine-major operation IDs.
extern "C" int solve_shifting_bottleneck(
    int j, int m, const int *machines, const int *durations, int horizon,
    double seconds, uint64_t seed, const int *initial, int *starts, int *orders) {
    return solve(true, j, m, machines, durations, horizon, seconds, seed,
                 initial, starts, orders);
}

extern "C" int solve_critical_block_tabu(
    int j, int m, const int *machines, const int *durations, int horizon,
    double seconds, uint64_t seed, const int *initial, int *starts, int *orders) {
    return solve(false, j, m, machines, durations, horizon, seconds, seed,
                 initial, starts, orders);
}
