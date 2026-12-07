/*
 * AI Lab - Practice Problem 56: Image segmentation - ACO
 * ------------------------------------------------------------
 * Standalone solution extracted from q_ans.cpp.
 *
 * Compile : g++ -O2 -std=c++11 q56.cpp -o q56
 * Run     : ./q56          (Windows: q56.exe)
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

void problem56() {
    banner(56, "Medical Image Segmentation - Ant Colony Optimisation (threshold search)");
    makeImage();
    double smooth[256], mx = 0, eta[256], tau[2][256];
    for (int i = 0; i < 256; i++) {                                      // moving average of histogram (window 9)
        double s = 0; for (int k = -4; k <= 4; k++) if (i + k >= 0 && i + k < 256) s += OTSU_H[i + k];
        smooth[i] = s / 9; mx = max(mx, smooth[i]);
    }
    for (int i = 0; i < 256; i++) { eta[i] = 1.0 / (1.0 + smooth[i] / mx * 20); tau[0][i] = tau[1][i] = 1; }   // valleys = good thresholds
    vector<int> best; double bf = -1;
    for (int it = 0; it < 40; it++) {
        vector<vector<int> > ts; vector<double> fs;
        for (int a = 0; a < 20; a++) {
            vector<int> t; int low = 1;
            for (int k = 0; k < 2; k++) {                                // thresholds are chosen in increasing order
                int hiLim = 255 - (1 - k) * 10;
                vector<int> lv; vector<double> w;
                for (int x = low; x < hiLim; x++) { lv.push_back(x); w.push_back(tau[k][x] * eta[x] * eta[x]); }
                int x = lv[pickWeighted(w)];
                t.push_back(x); low = x + 10;
            }
            double f = otsuVar(t);
            ts.push_back(t); fs.push_back(f);
            if (f > bf) { bf = f; best = t; }
        }
        for (int k = 0; k < 2; k++) for (int i = 0; i < 256; i++) tau[k][i] *= 0.7;
        for (int r = 0; r < 3; r++) {
            int bi = 0; for (size_t i = 1; i < fs.size(); i++) if (fs[i] > fs[bi]) bi = i;
            for (int k = 0; k < 2; k++) for (int x = max(0, ts[bi][k] - 2); x <= min(255, ts[bi][k] + 2); x++) tau[k][x] += fs[bi] / bf;
            fs[bi] = -1;
        }
    }
    double bv = -1; int b1 = 0, b2 = 0;
    for (int a = 1; a < 254; a++) for (int b = a + 1; b < 255; b++) { vector<int> t; t.push_back(a); t.push_back(b); double v = otsuVar(t); if (v > bv) { bv = v; b1 = a; b2 = b; } }
    vector<int> man; man.push_back(100); man.push_back(200);
    cout << "ACO thresholds         = [" << best[0] << ", " << best[1] << "]   between-class variance = " << bf << "\n";
    cout << "Exhaustive Otsu        = [" << b1 << ", " << b2 << "]   between-class variance = " << bv << "\n";
    cout << "Manual guess (100,200) = [100, 200]   between-class variance = " << otsuVar(man) << "\n";
}
// ===================================================================
//                              DRIVER
// ===================================================================
int main() {
    srand((unsigned)time(0));
    cout << fixed << setprecision(2);
    interactive = false;
    problem56();
    return 0;
}
