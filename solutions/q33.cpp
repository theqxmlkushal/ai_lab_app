/*
 * AI Lab - Practice Problem 33: Neural net hyper-parameters - GA
 * ------------------------------------------------------------
 * Standalone solution extracted from q_ans.cpp.
 *
 * Compile : g++ -O2 -std=c++11 q33.cpp -o q33
 * Run     : ./q33          (Windows: q33.exe)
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

struct Indiv { vector<double> g; double f; };
int gaMode = 0, gaN = 0;
double (*gaFit)(vector<double>&) = 0;
vector<double> gaLo, gaHi, gaSig;
bool gaMin = true;

bool gaLess(const Indiv& a, const Indiv& b) { return gaMin ? a.f < b.f : a.f > b.f; }

void gaInit(Indiv& ind) {
    ind.g.assign(gaN, 0);
    if (gaMode == 0) {
        for (int i = 0; i < gaN; i++) ind.g[i] = i;
        for (int i = gaN - 1; i > 0; i--) swap(ind.g[i], ind.g[rand() % (i + 1)]);
    } else if (gaMode == 1) {
        for (int i = 0; i < gaN; i++) ind.g[i] = rndR(gaLo[i], gaHi[i]);
    } else {
        for (int i = 0; i < gaN; i++) ind.g[i] = rand() % (int)gaHi[i];
    }
}
vector<double> orderCross(vector<double>& a, vector<double>& b, int i, int j) {
    vector<double> child(gaN, -1);
    vector<bool> used(gaN, false);
    for (int k = i; k <= j; k++) { child[k] = a[k]; used[(int)a[k]] = true; }
    int pos = 0;
    for (int k = 0; k < gaN; k++) {
        if (used[(int)b[k]]) continue;
        while (child[pos] != -1) pos++;
        child[pos] = b[k];
    }
    return child;
}
void gaCross(vector<double>& a, vector<double>& b, vector<double>& c1, vector<double>& c2) {
    if (gaMode == 0) {
        int i = rand() % gaN, j = rand() % gaN;
        if (i > j) swap(i, j);
        c1 = orderCross(a, b, i, j); c2 = orderCross(b, a, i, j);
    } else if (gaMode == 1) {
        double al = rnd();
        c1.assign(gaN, 0); c2.assign(gaN, 0);
        for (int i = 0; i < gaN; i++) { c1[i] = al * a[i] + (1 - al) * b[i]; c2[i] = al * b[i] + (1 - al) * a[i]; }
    } else {
        int k = 1 + rand() % (gaN - 1);
        c1 = a; c2 = b;
        for (int i = k; i < gaN; i++) { c1[i] = b[i]; c2[i] = a[i]; }
    }
}
void gaMutate(vector<double>& c) {
    if (gaMode == 0) {
        int i = rand() % gaN, j = rand() % gaN;
        swap(c[i], c[j]);
    } else if (gaMode == 1) {
        int i = rand() % gaN;
        c[i] = clampD(c[i] + gauss() * gaSig[i], gaLo[i], gaHi[i]);
    } else {
        int i = rand() % gaN;
        c[i] = rand() % (int)gaHi[i];
    }
}
// returns best fitness; best = best chromosome; hist = best fitness per generation
double runGA(int pop, int gens, double mutRate, vector<double>& best, vector<double>& hist) {
    vector<Indiv> P(pop);
    for (int i = 0; i < pop; i++) gaInit(P[i]);
    double bestF = 0; bool have = false;
    hist.clear();
    for (int gen = 0; gen < gens; gen++) {
        for (int i = 0; i < pop; i++) P[i].f = gaFit(P[i].g);
        sort(P.begin(), P.end(), gaLess);
        if (!have || (gaMin ? P[0].f < bestF : P[0].f > bestF)) { bestF = P[0].f; best = P[0].g; have = true; }
        hist.push_back(bestF);
        vector<Indiv> nxt;
        nxt.push_back(P[0]); nxt.push_back(P[1]);                    // elitism
        while ((int)nxt.size() < pop) {
            int a = min(min(rand() % pop, rand() % pop), rand() % pop);
            int b = min(min(rand() % pop, rand() % pop), rand() % pop);
            vector<double> c1, c2;
            if (rnd() < 0.9) gaCross(P[a].g, P[b].g, c1, c2); else { c1 = P[a].g; c2 = P[b].g; }
            if (rnd() < mutRate) gaMutate(c1);
            if (rnd() < mutRate) gaMutate(c2);
            Indiv i1, i2; i1.g = c1; i2.g = c2;
            nxt.push_back(i1);
            if ((int)nxt.size() < pop) nxt.push_back(i2);
        }
        P = nxt;
    }
    return bestF;
}
void gaSetReal(int n, double lo, double hi) {
    gaMode = 1; gaN = n;
    gaLo.assign(n, lo); gaHi.assign(n, hi); gaSig.assign(n, 0.1 * (hi - lo));
}
void gaSetInt(int n, int range) { gaMode = 2; gaN = n; gaHi.assign(n, range); }
void gaSetPerm(int n) { gaMode = 0; gaN = n; }
void showHist(vector<double>& h) {
    cout << "Best fitness: generation 1 = " << h[0] << "  ->  last generation = " << h[h.size() - 1] << "\n";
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

void problem33() {
    banner(33, "Neural Network Hyper-parameter Optimisation - Genetic Algorithm");
    mlpInit();
    gaMode = 1; gaN = 4;
    double lo[4] = {-4, 1, 4, 0}, hi[4] = {-1, 3, 64, 3};
    gaLo.assign(lo, lo + 4); gaHi.assign(hi, hi + 4); gaSig.assign(4, 0);
    for (int i = 0; i < 4; i++) gaSig[i] = 0.3 * (hi[i] - lo[i]);
    gaFit = mlpFit; gaMin = false;
    vector<double> best, hist;
    double bf = runGA(8, 6, 0.6, best, hist);
    cout << "Best validation accuracy per generation:"; for (size_t i = 0; i < hist.size(); i++) cout << " " << hist[i];
    cout << "\n"; mlpShow(best);
    vector<double> def; def.push_back(-3); def.push_back(1); def.push_back(32); def.push_back(1);
    cout << "Validation accuracy = " << bf << "   Test accuracy = " << mlpTest(best) << "\n";
    cout << "Default MLP (lr=1e-3, 1 layer x 32, batch 32) test accuracy = " << mlpTest(def) << "\n";
}
// ===================================================================
//                              DRIVER
// ===================================================================
int main() {
    srand((unsigned)time(0));
    cout << fixed << setprecision(2);
    interactive = false;
    problem33();
    return 0;
}
