/*
 * AI Lab - Practice Problem 55: Feature selection - ACO
 * ------------------------------------------------------------
 * Standalone solution extracted from q_ans.cpp.
 *
 * Compile : g++ -O2 -std=c++11 q55.cpp -o q55
 * Run     : ./q55          (Windows: q55.exe)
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
// k-NN accuracy: train set (tr) and test set (te) restricted to the columns in 'cols'
double knnAcc(Data& tr, Data& te, vector<int>& cols, int k) {
    int correct = 0;
    for (size_t t = 0; t < te.X.size(); t++) {
        vector<pair<double, int> > d;
        for (size_t i = 0; i < tr.X.size(); i++) {
            double s = 0;
            for (size_t c = 0; c < cols.size(); c++) { double diff = te.X[t][cols[c]] - tr.X[i][cols[c]]; s += diff * diff; }
            d.push_back(make_pair(s, tr.y[i]));
        }
        sort(d.begin(), d.end());
        int ones = 0;
        for (int i = 0; i < k; i++) ones += d[i].second;
        int pred = (2 * ones > k) ? 1 : 0;
        if (pred == te.y[t]) correct++;
    }
    return (double)correct / te.X.size();
}
Data FS_ALL, FS_TR, FS_TE;
map<int, double> fsCache;
void fsInit() {
    FS_ALL = makeData(500, 20, 5, 5, 0.0);
    FS_TR = subset(FS_ALL, 0, 350); FS_TE = subset(FS_ALL, 350, 500);
    fsCache.clear();
}
// fitness of a feature mask = 3-fold CV accuracy of 5-NN - 0.01 * (number of features)
double fsFit(vector<double>& g) {
    int key = 0; vector<int> cols;
    for (size_t i = 0; i < g.size(); i++) if (g[i] > 0.5) { key |= (1 << i); cols.push_back(i); }
    if (cols.empty()) return 0;
    if (fsCache.count(key)) return fsCache[key];
    double acc = 0;
    for (int f = 0; f < 3; f++) {
        Data a, b;
        for (size_t i = 0; i < FS_TR.X.size(); i++) {
            Data& dst = ((int)i % 3 == f) ? b : a;
            dst.X.push_back(FS_TR.X[i]); dst.y.push_back(FS_TR.y[i]);
        }
        acc += knnAcc(a, b, cols, 5) / 3;
    }
    return fsCache[key] = acc - 0.01 * cols.size();
}
void fsReport(vector<double>& g) {
    vector<int> cols, all;
    for (size_t i = 0; i < g.size(); i++) { all.push_back(i); if (g[i] > 0.5) cols.push_back(i); }
    cout << "  Binary mask       : ";
    for (size_t i = 0; i < g.size(); i++) cout << (g[i] > 0.5 ? 1 : 0);
    cout << "\n  Selected features : ";
    for (size_t i = 0; i < cols.size(); i++) cout << cols[i] << " ";
    cout << "(" << cols.size() << " of 20)\n";
    cout << "  Test accuracy, all 20 features : " << knnAcc(FS_TR, FS_TE, all, 5) << "\n";
    cout << "  Test accuracy, selected subset : " << knnAcc(FS_TR, FS_TE, cols, 5) << "\n";
}

void problem55() {
    banner(55, "Feature Selection - Ant Colony Optimisation");
    fsInit();
    double eta[20], tau[20], maxRel = 0;
    for (int f = 0; f < 20; f++) {                                       // heuristic = class separation of each feature
        double m[2] = {0, 0}, c[2] = {0, 0}, v = 0;
        for (size_t i = 0; i < FS_TR.X.size(); i++) { m[FS_TR.y[i]] += FS_TR.X[i][f]; c[FS_TR.y[i]]++; }
        m[0] /= c[0]; m[1] /= c[1];
        for (size_t i = 0; i < FS_TR.X.size(); i++) { double d = FS_TR.X[i][f] - m[FS_TR.y[i]]; v += d * d; }
        v = sqrt(v / FS_TR.X.size());
        eta[f] = fabs(m[1] - m[0]) / (v + 1e-9); maxRel = max(maxRel, eta[f]); tau[f] = 1;
    }
    for (int f = 0; f < 20; f++) eta[f] = eta[f] / maxRel + 0.05;
    vector<double> best; double bf = -INF;
    for (int it = 0; it < 20; it++) {
        vector<vector<double> > masks; vector<double> fits;
        for (int a = 0; a < 12; a++) {
            int k = rndI(3, 10);
            vector<int> avail; for (int i = 0; i < 20; i++) avail.push_back(i);
            vector<double> mask(20, 0);
            for (int s = 0; s < k; s++) {                                // ant builds a subset feature by feature
                vector<double> w; for (size_t i = 0; i < avail.size(); i++) w.push_back(tau[avail[i]] * eta[avail[i]] * eta[avail[i]]);
                int pi = pickWeighted(w);
                mask[avail[pi]] = 1; avail.erase(avail.begin() + pi);
            }
            double f = fsFit(mask);
            masks.push_back(mask); fits.push_back(f);
            if (f > bf) { bf = f; best = mask; }
        }
        for (int f = 0; f < 20; f++) tau[f] *= 0.7;
        for (int t = 0; t < 3; t++) {                                    // the 3 best ants deposit pheromone
            int bi = 0; for (size_t i = 1; i < fits.size(); i++) if (fits[i] > fits[bi]) bi = i;
            for (int f = 0; f < 20; f++) if (masks[bi][f] > 0.5) tau[f] += 2 * fits[bi];
            fits[bi] = -INF;
        }
    }
    cout << "Best fitness (CV accuracy - 0.01*features) = " << bf << "\n";
    fsReport(best);
}
// ===================================================================
//                              DRIVER
// ===================================================================
int main() {
    srand((unsigned)time(0));
    cout << fixed << setprecision(2);
    interactive = false;
    problem55();
    return 0;
}
