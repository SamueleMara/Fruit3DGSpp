/*
 * Exact s-t maximum flow / minimum cut (Dinic's algorithm) on a sparse graph
 * with double capacities. Built on first use by fruit3dgspp.native (gcc ->
 * shared library, loaded with ctypes).
 *
 * Graph: n nodes; m "edge pairs" (u[k], v[k]) with forward capacity cuv[k]
 * (u -> v) and backward capacity cvu[k] (v -> u). Each pair is stored as two
 * arcs 2k and 2k+1 that are each other's residual reverse, so a pair with both
 * capacities > 0 is an undirected-style edge and terminal links are pairs with
 * one capacity 0.
 *
 * Dinic: repeat { BFS level graph from s over arcs with residual > eps;
 * blocking flow by iterative DFS with current-arc pointers }. Residuals
 * <= eps count as saturated (floating-point termination guard; the caller
 * chooses eps relative to the capacity scale).
 *
 * Output: the flow value, and source_side[i] = 1 for nodes reachable from s
 * in the final residual graph (the minimum cut's source set).
 */
#include <stdlib.h>
#include <string.h>

int fruit3dgspp_maxflow(int n, int m, const int *u, const int *v, const double *cuv, const double *cvu,
                        int s, int t, double eps, double *flow_value, unsigned char *source_side) {
    int narcs = 2 * m;
    int *head = (int *)malloc(sizeof(int) * n);
    int *nxt = (int *)malloc(sizeof(int) * (narcs > 0 ? narcs : 1));
    int *to = (int *)malloc(sizeof(int) * (narcs > 0 ? narcs : 1));
    double *res = (double *)malloc(sizeof(double) * (narcs > 0 ? narcs : 1));
    int *level = (int *)malloc(sizeof(int) * n);
    int *it = (int *)malloc(sizeof(int) * n);
    int *queue = (int *)malloc(sizeof(int) * n);
    int *path = (int *)malloc(sizeof(int) * (n + 1));
    if (!head || !nxt || !to || !res || !level || !it || !queue || !path) {
        free(head); free(nxt); free(to); free(res); free(level); free(it); free(queue); free(path);
        return -1;
    }
    for (int i = 0; i < n; i++) head[i] = -1;
    for (int k = m - 1; k >= 0; k--) {          /* reverse order: adjacency lists keep input order */
        int a = 2 * k, b = 2 * k + 1;
        to[a] = v[k]; res[a] = cuv[k]; nxt[a] = head[u[k]]; head[u[k]] = a;
        to[b] = u[k]; res[b] = cvu[k]; nxt[b] = head[v[k]]; head[v[k]] = b;
    }
    double total = 0.0;
    for (;;) {
        /* BFS level graph */
        for (int i = 0; i < n; i++) level[i] = -1;
        int qh = 0, qt = 0;
        level[s] = 0; queue[qt++] = s;
        while (qh < qt) {
            int x = queue[qh++];
            for (int e = head[x]; e != -1; e = nxt[e]) {
                if (res[e] > eps && level[to[e]] < 0) { level[to[e]] = level[x] + 1; queue[qt++] = to[e]; }
            }
        }
        if (level[t] < 0) break;
        memcpy(it, head, sizeof(int) * n);
        /* blocking flow: iterative DFS along level-increasing arcs */
        for (;;) {
            int x = s, top = 0, found = 0;
            for (;;) {
                if (x == t) { found = 1; break; }
                while (it[x] != -1 && !(res[it[x]] > eps && level[to[it[x]]] == level[x] + 1)) it[x] = nxt[it[x]];
                if (it[x] == -1) {                      /* dead end: retreat */
                    if (x == s) break;
                    level[x] = -1;
                    top--;
                    x = top > 0 ? to[path[top - 1]] : s;
                    it[x] = nxt[it[x]];
                    continue;
                }
                path[top++] = it[x];
                x = to[it[x]];
            }
            if (!found) break;
            double f = res[path[0]];
            for (int k = 1; k < top; k++) if (res[path[k]] < f) f = res[path[k]];
            for (int k = 0; k < top; k++) { res[path[k]] -= f; res[path[k] ^ 1] += f; }
            total += f;
        }
    }
    /* minimum cut: nodes reachable from s in the residual graph */
    memset(source_side, 0, (size_t)n);
    int qh = 0, qt = 0;
    source_side[s] = 1; queue[qt++] = s;
    while (qh < qt) {
        int x = queue[qh++];
        for (int e = head[x]; e != -1; e = nxt[e]) {
            if (res[e] > eps && !source_side[to[e]]) { source_side[to[e]] = 1; queue[qt++] = to[e]; }
        }
    }
    *flow_value = total;
    free(head); free(nxt); free(to); free(res); free(level); free(it); free(queue); free(path);
    return 0;
}
