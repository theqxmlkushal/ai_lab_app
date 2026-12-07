/*
 * AI Lab - Practice Problem 43: Neural net hyper-parameters - PSO
 * ------------------------------------------------------------
 * Standalone solution extracted from q_ans.cpp.
 *
 * Compile : g++ -O2 -std=c++11 q43.cpp -o q43
 * Run     : ./q43          (Windows: q43.exe)
 *
 * Random data uses rand(); rerun for a different sample.
 */

#include <iostream>
#include <iomanip>
#include <sstream>
#include <vector>
#include <string>
#include <queue>
#include <map>
#include <set>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <ctime>
using namespace std;

const double INF = 1e18;
const double PI = 3.14159265358979;
bool interactive = false;

double rnd() { return rand() / (RAND_MAX + 1.0); }                    // [0,1)
double rndR(double a, double b) { return a + (b - a) * rnd(); }       // [a,b)
int rndI(int a, int b) { return a + rand() % (b - a + 1); }           // [a,b] inclusive
double gauss() { double u = rnd() + 1e-12, v = rnd(); return sqrt(-2.0 * log(u)) * cos(2 * PI * v); }
double clampD(double x, double lo, double hi) { if (x < lo) return lo; if (x > hi) return hi; return x; }
int roundI(double x) { return (int)floor(x + 0.5); }

string Si(int x) { return to_string(x); }
string Sd(double x, int d = 2) { ostringstream o; o << fixed << setprecision(d) << x; return o.str(); }
string pad(string s, int w) { while ((int)s.size() < w) s += " "; return s; }
void printRow(vector<string> cells, int w = 14) {
    cout << "  ";
    for (size_t i = 0; i < cells.size(); i++) cout << pad(cells[i], w) << " ";
    cout << "\n";
}
void banner(int n, string title) {
    cout << "\n" << string(78, '=') << "\nPROBLEM " << n << ": " << title << "\n" << string(78, '=') << "\n";
}
bool has(vector<string>& v, string s) {
    for (size_t i = 0; i < v.size(); i++) if (v[i] == s) return true;
    return false;
}
// pick index with probability proportional to weights
int pickWeighted(vector<double>& w) {
    double sum = 0;
    for (size_t i = 0; i < w.size(); i++) sum += w[i];
    double r = rnd() * sum, acc = 0;
    for (size_t i = 0; i < w.size(); i++) { acc += w[i]; if (r <= acc) return i; }
    return w.size() - 1;
}

double (*psoFit)(vector<double>&) = 0;
void (*psoRepair)(vector<double>&) = 0;
vector<double> psoLo, psoHi;

void psoSetBounds(int D, double lo, double hi) { psoLo.assign(D, lo); psoHi.assign(D, hi); }
double runPSO(int D, int np, int iters, bool minimize, vector<double>& gbest, vector<double>& hist) {
    double w = 0.72, c1 = 1.5, c2 = 1.5;
    vector<vector<double> > X(np, vector<double>(D)), V(np, vector<double>(D)), pb(np);
    vector<double> pf(np);
    for (int i = 0; i < np; i++) {
        for (int d = 0; d < D; d++) {
            X[i][d] = rndR(psoLo[d], psoHi[d]);
            V[i][d] = rndR(-(psoHi[d] - psoLo[d]), psoHi[d] - psoLo[d]) * 0.1;
        }
        if (psoRepair) psoRepair(X[i]);
        pb[i] = X[i]; pf[i] = psoFit(X[i]);
    }
    int gi = 0;
    for (int i = 1; i < np; i++) if (minimize ? pf[i] < pf[gi] : pf[i] > pf[gi]) gi = i;
    gbest = pb[gi]; double gfit = pf[gi];
    hist.clear();
    for (int it = 0; it < iters; it++) {
        for (int i = 0; i < np; i++) {
            for (int d = 0; d < D; d++) {
                double vmax = 0.5 * (psoHi[d] - psoLo[d]);
                V[i][d] = w * V[i][d] + c1 * rnd() * (pb[i][d] - X[i][d]) + c2 * rnd() * (gbest[d] - X[i][d]);
                V[i][d] = clampD(V[i][d], -vmax, vmax);
                X[i][d] = clampD(X[i][d] + V[i][d], psoLo[d], psoHi[d]);
            }
            if (psoRepair) psoRepair(X[i]);
            double f = psoFit(X[i]);
            if (minimize ? f < pf[i] : f > pf[i]) { pf[i] = f; pb[i] = X[i]; }
            if (minimize ? pf[i] < gfit : pf[i] > gfit) { gfit = pf[i]; gbest = pb[i]; }
        }
        hist.push_back(gfit);
    }
    return gfit;
}
// Binary PSO: sigmoid(velocity) = probability that a bit is 1. Maximises psoFit.
double runBinaryPSO(int D, int np, int iters, vector<double>& gbest, vector<double>& hist) {
    double w = 0.8, c1 = 1.5, c2 = 1.5, vmax = 4.0;
    vector<vector<double> > X(np, vector<double>(D)), V(np, vector<double>(D)), pb(np);
    vector<double> pf(np);
    for (int i = 0; i < np; i++) {
        for (int d = 0; d < D; d++) { X[i][d] = rand() % 2; V[i][d] = rndR(-1, 1); }
        pb[i] = X[i]; pf[i] = psoFit(X[i]);
    }
    int gi = 0;
    for (int i = 1; i < np; i++) if (pf[i] > pf[gi]) gi = i;
    gbest = pb[gi]; double gfit = pf[gi];
    hist.clear();
    for (int it = 0; it < iters; it++) {
        for (int i = 0; i < np; i++) {
            for (int d = 0; d < D; d++) {
                V[i][d] = clampD(w * V[i][d] + c1 * rnd() * (pb[i][d] - X[i][d]) + c2 * rnd() * (gbest[d] - X[i][d]), -vmax, vmax);
                X[i][d] = (rnd() < 1.0 / (1.0 + exp(-V[i][d]))) ? 1 : 0;
            }
            double f = psoFit(X[i]);
            if (f > pf[i]) { pf[i] = f; pb[i] = X[i]; }
            if (pf[i] > gfit) { gfit = pf[i]; gbest = pb[i]; }
        }
        hist.push_back(gfit);
    }
    return gfit;
}
vector<int> argsort(vector<double>& x) {
    vector<pair<double, int> > p;
    for (size_t i = 0; i < x.size(); i++) p.push_back(make_pair(x[i], (int)i));
    sort(p.begin(), p.end());
    vector<int> r; for (size_t i = 0; i < p.size(); i++) r.push_back(p[i].second);
    return r;
}

struct Data { vector<vector<double> > X; vector<int> y; };
// first 'ninf' columns informative, next 'nred' are linear mixes of them, rest is noise
Data makeData(int n, int nf, int ninf, int nred, double flip) {
    Data d; d.X.assign(n, vector<double>(nf, 0)); d.y.assign(n, 0);
    double coef[10][10];
    for (int i = 0; i < ninf; i++) for (int j = 0; j < nred; j++) coef[i][j] = rndR(-1, 1);
    for (int i = 0; i < n; i++) {
        int y = rand() % 2;
        for (int j = 0; j < ninf; j++) d.X[i][j] = gauss() + (y ? 1.0 : -1.0);
        for (int j = 0; j < nred; j++) { double s = 0; for (int k = 0; k < ninf; k++) s += coef[k][j] * d.X[i][k]; d.X[i][ninf + j] = s; }
        for (int j = ninf + nred; j < nf; j++) d.X[i][j] = gauss();
        if (rnd() < flip) y = 1 - y;
        d.y[i] = y;
    }
    return d;
}
Data subset(Data& d, int from, int to) {
    Data s;
    for (int i = from; i < to; i++) { s.X.push_back(d.X[i]); s.y.push_back(d.y[i]); }
    return s;
}

// ---- small multi-layer perceptron: tanh hidden layers, sigmoid output, mini-batch SGD ----
double mlpAccuracy(double lr, int layers, int neurons, int batch, Data& tr, Data& ev) {
    int nf = tr.X[0].size(), L = layers + 1;
    vector<int> sz(L + 1);
    sz[0] = nf; for (int l = 1; l <= layers; l++) sz[l] = neurons; sz[L] = 1;
    vector<vector<vector<double> > > W(L), gW(L);
    vector<vector<double> > B(L), gB(L);
    for (int l = 0; l < L; l++) {
        W[l].assign(sz[l + 1], vector<double>(sz[l], 0));
        for (int j = 0; j < sz[l + 1]; j++) for (int i = 0; i < sz[l]; i++) W[l][j][i] = gauss() * sqrt(1.0 / sz[l]);
        gW[l] = W[l]; B[l].assign(sz[l + 1], 0); gB[l] = B[l];
    }
    vector<vector<double> > a(L + 1), d(L + 1);
    for (int l = 0; l <= L; l++) { a[l].assign(sz[l], 0); d[l].assign(sz[l], 0); }
    int n = tr.X.size();
    for (int ep = 0; ep < 30; ep++) {
        for (int s = 0; s < n; s += batch) {
            int e = min(n, s + batch);
            for (int l = 0; l < L; l++) { for (size_t j = 0; j < gW[l].size(); j++) { fill(gW[l][j].begin(), gW[l][j].end(), 0.0); } fill(gB[l].begin(), gB[l].end(), 0.0); }
            for (int k = s; k < e; k++) {
                a[0] = tr.X[k];
                for (int l = 0; l < L; l++)                                         // forward
                    for (int j = 0; j < sz[l + 1]; j++) {
                        double z = B[l][j];
                        for (int i = 0; i < sz[l]; i++) z += W[l][j][i] * a[l][i];
                        a[l + 1][j] = (l == L - 1) ? 1.0 / (1.0 + exp(-z)) : tanh(z);
                    }
                d[L][0] = a[L][0] - tr.y[k];                                        // backward
                for (int l = L - 1; l >= 0; l--) {
                    for (int j = 0; j < sz[l + 1]; j++) {
                        gB[l][j] += d[l + 1][j];
                        for (int i = 0; i < sz[l]; i++) gW[l][j][i] += d[l + 1][j] * a[l][i];
                    }
                    if (l > 0) for (int i = 0; i < sz[l]; i++) {
                        double sum = 0;
                        for (int j = 0; j < sz[l + 1]; j++) sum += W[l][j][i] * d[l + 1][j];
                        d[l][i] = sum * (1 - a[l][i] * a[l][i]);
                    }
                }
            }
            double sc = lr / (e - s);
            for (int l = 0; l < L; l++) for (int j = 0; j < sz[l + 1]; j++) {
                B[l][j] -= sc * gB[l][j];
                for (int i = 0; i < sz[l]; i++) W[l][j][i] -= sc * gW[l][j][i];
            }
        }
    }
    int correct = 0;
    for (size_t k = 0; k < ev.X.size(); k++) {
        a[0] = ev.X[k];
        for (int l = 0; l < L; l++)
            for (int j = 0; j < sz[l + 1]; j++) {
                double z = B[l][j];
                for (int i = 0; i < sz[l]; i++) z += W[l][j][i] * a[l][i];
                a[l + 1][j] = (l == L - 1) ? 1.0 / (1.0 + exp(-z)) : tanh(z);
            }
        if ((a[L][0] > 0.5 ? 1 : 0) == ev.y[k]) correct++;
    }
    return (double)correct / ev.X.size();
}
// hyper-parameter vector = [log10(learning rate), hidden layers, neurons per layer, batch-size index]
Data MLP_ALL, MLP_TR, MLP_VA, MLP_TE;
map<string, double> mlpCache;
int BATCHES[4] = {16, 32, 64, 128};
void mlpInit() {
    MLP_ALL = makeData(400, 15, 8, 3, 0.05);
    MLP_TR = subset(MLP_ALL, 0, 240); MLP_VA = subset(MLP_ALL, 240, 320); MLP_TE = subset(MLP_ALL, 320, 400);
    mlpCache.clear();
}
void mlpDecode(vector<double>& g, double& lr, int& layers, int& neurons, int& bi) {
    lr = pow(10.0, floor(g[0] * 100 + 0.5) / 100);
    layers = (int)clampD(roundI(g[1]), 1, 3);
    neurons = (int)clampD(roundI(g[2]), 4, 64);
    bi = (int)clampD(roundI(g[3]), 0, 3);
}
double mlpFit(vector<double>& g) {                                     // validation accuracy (cached)
    double lr; int ly, nu, bi;
    mlpDecode(g, lr, ly, nu, bi);
    string key = Sd(lr, 5) + "_" + Si(ly) + "_" + Si(nu) + "_" + Si(bi);
    if (!mlpCache.count(key)) mlpCache[key] = mlpAccuracy(lr, ly, nu, BATCHES[bi], MLP_TR, MLP_VA);
    return mlpCache[key];
}
double mlpTest(vector<double>& g) {
    double lr; int ly, nu, bi;
    mlpDecode(g, lr, ly, nu, bi);
    return mlpAccuracy(lr, ly, nu, BATCHES[bi], MLP_TR, MLP_TE);
}
void mlpShow(vector<double>& g) {
    double lr; int ly, nu, bi;
    mlpDecode(g, lr, ly, nu, bi);
    cout << "Best hyper-parameters: learning rate = " << Sd(lr, 5) << ", hidden layers = " << ly << ", neurons/layer = " << nu << ", batch size = " << BATCHES[bi] << "\n";
}

void problem43() {
    banner(43, "Neural Network Hyper-parameter Optimisation - Particle Swarm Optimisation");
    mlpInit();
    double lo[4] = {-4, 1, 4, 0}, hi[4] = {-1, 3, 64, 3};
    psoLo.assign(lo, lo + 4); psoHi.assign(hi, hi + 4);
    psoFit = mlpFit; psoRepair = 0;
    vector<double> best, hist;
    double bf = runPSO(4, 8, 6, false, best, hist);
    cout << "gBest validation accuracy per iteration:"; for (size_t i = 0; i < hist.size(); i++) cout << " " << hist[i];
    cout << "\n"; mlpShow(best);
    vector<double> def; def.push_back(-3); def.push_back(1); def.push_back(32); def.push_back(1);
    cout << "BEFORE (default lr=1e-3, 1x32, batch 32): val = " << mlpFit(def) << "  test = " << mlpTest(def) << "\n";
    cout << "AFTER  (PSO)                            : val = " << bf << "  test = " << mlpTest(best) << "\n";
    cout << "(If test accuracy does not improve, the search over-fitted the small validation set.)\n";
}
// ===================================================================
//                              DRIVER
// ===================================================================
int main() {
    srand((unsigned)time(0));
    cout << fixed << setprecision(2);
    interactive = false;
    problem43();
    return 0;
}
