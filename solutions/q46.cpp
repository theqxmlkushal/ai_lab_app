/*
 * AI Lab - Practice Problem 46: Image segmentation - PSO (Otsu)
 * ------------------------------------------------------------
 * Standalone solution extracted from q_ans.cpp.
 *
 * Compile : g++ -O2 -std=c++11 q46.cpp -o q46
 * Run     : ./q46          (Windows: q46.exe)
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

int IMG[120][120];
double OTSU_H[256];
void makeImage() {                                                    // dark background, grey organ, bright lesion + noise
    for (int y = 0; y < 120; y++) for (int x = 0; x < 120; x++) {
        double v = 40;
        if ((y - 60.0) * (y - 60.0) + (x - 60.0) * (x - 60.0) < (120 * 0.38) * (120 * 0.38)) v = 120;
        if ((y - 48.0) * (y - 48.0) + (x - 66.0) * (x - 66.0) < (120 * 0.12) * (120 * 0.12)) v = 210;
        v += gauss() * 12;
        IMG[y][x] = (int)clampD(floor(v), 0, 255);
    }
    for (int i = 0; i < 256; i++) OTSU_H[i] = 0;
    for (int y = 0; y < 120; y++) for (int x = 0; x < 120; x++) OTSU_H[IMG[y][x]]++;
}
double otsuVar(vector<int>& t) {                                      // sum_k w_k * (mu_k - mu_total)^2   (maximise)
    double total = 0, muT = 0;
    for (int i = 0; i < 256; i++) total += OTSU_H[i];
    for (int i = 0; i < 256; i++) muT += i * OTSU_H[i] / total;
    vector<int> e; e.push_back(0);
    vector<int> ts = t; sort(ts.begin(), ts.end());
    for (size_t i = 0; i < ts.size(); i++) e.push_back(ts[i]);
    e.push_back(256);
    double var = 0;
    for (size_t k = 0; k + 1 < e.size(); k++) {
        double w = 0, mu = 0;
        for (int i = e[k]; i < e[k + 1]; i++) { w += OTSU_H[i] / total; mu += i * OTSU_H[i] / total; }
        if (w > 0) { mu /= w; var += w * (mu - muT) * (mu - muT); }
    }
    return var;
}
double fit46(vector<double>& x) { vector<int> t; t.push_back(roundI(x[0])); t.push_back(roundI(x[1])); return otsuVar(t); }

void problem46() {
    banner(46, "Medical Image Segmentation - PSO with Otsu between-class variance");
    makeImage();
    psoSetBounds(2, 1, 254); psoFit = fit46; psoRepair = 0;
    vector<double> best, hist;
    double bf = runPSO(2, 20, 40, false, best, hist);
    vector<int> t; t.push_back(roundI(best[0])); t.push_back(roundI(best[1])); sort(t.begin(), t.end());
    cout << "Synthetic 3-region image (background / organ / lesion), 2 thresholds -> 3 classes\n";
    cout << "PSO thresholds = [" << t[0] << ", " << t[1] << "]   between-class variance = " << bf << "\n";
    double bv = -1; int b1 = 0, b2 = 0;                                // exhaustive reference
    for (int a = 1; a < 254; a++) for (int b = a + 1; b < 255; b++) {
        vector<int> tt; tt.push_back(a); tt.push_back(b);
        double v = otsuVar(tt);
        if (v > bv) { bv = v; b1 = a; b2 = b; }
    }
    cout << "Exhaustive Otsu reference = [" << b1 << ", " << b2 << "]   variance = " << bv << "\n";
    int cnt[3] = {0, 0, 0};
    for (int y = 0; y < 120; y++) for (int x = 0; x < 120; x++) { int p = IMG[y][x]; cnt[(p >= t[0]) + (p >= t[1])]++; }
    for (int c = 0; c < 3; c++) cout << "   class " << c << ": " << cnt[c] << " pixels\n";
}
// ===================================================================
//                              DRIVER
// ===================================================================
int main() {
    srand((unsigned)time(0));
    cout << fixed << setprecision(2);
    interactive = false;
    problem46();
    return 0;
}
