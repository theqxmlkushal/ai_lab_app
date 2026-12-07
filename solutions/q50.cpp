/*
 * AI Lab - Practice Problem 50: Tourist itinerary - ACO
 * ------------------------------------------------------------
 * Standalone solution extracted from q_ans.cpp.
 *
 * Compile : g++ -O2 -std=c++11 q50.cpp -o q50
 * Run     : ./q50          (Windows: q50.exe)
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

int TN = 0;
double TD[12][12];
double acoTSP(int ants, int iters, double alpha, double beta, double rho, double Q, vector<int>& bestTour, vector<double>& hist) {
    double tau[12][12], eta[12][12], bestLen = INF;
    for (int i = 0; i < TN; i++) for (int j = 0; j < TN; j++) { tau[i][j] = 1; eta[i][j] = 1.0 / (TD[i][j] + (i == j ? 1 : 0)); }
    hist.clear();
    for (int it = 0; it < iters; it++) {
        vector<vector<int> > tours; vector<double> lens;
        for (int a = 0; a < ants; a++) {
            vector<int> tour; tour.push_back(0);
            vector<bool> vis(TN, false); vis[0] = true;
            while ((int)tour.size() < TN) {
                int i = tour.back();
                vector<int> cand; vector<double> w;
                for (int j = 0; j < TN; j++) if (!vis[j]) { cand.push_back(j); w.push_back(pow(tau[i][j], alpha) * pow(eta[i][j], beta)); }
                int nx = cand[pickWeighted(w)];
                tour.push_back(nx); vis[nx] = true;
            }
            double L = 0;
            for (int k = 0; k < TN; k++) L += TD[tour[k]][tour[(k + 1) % TN]];
            tours.push_back(tour); lens.push_back(L);
            if (L < bestLen) { bestLen = L; bestTour = tour; }
        }
        for (int i = 0; i < TN; i++) for (int j = 0; j < TN; j++) tau[i][j] *= (1 - rho);       // evaporation
        for (size_t a = 0; a < tours.size(); a++)                                                  // deposit
            for (int k = 0; k < TN; k++) {
                int x = tours[a][k], y = tours[a][(k + 1) % TN];
                tau[x][y] += Q / lens[a]; tau[y][x] += Q / lens[a];
            }
        hist.push_back(bestLen);
    }
    bestTour.push_back(0);
    return bestLen;
}

double CX[12], CY[12];

void problem50() {
    banner(50, "Tourist Route Recommendation - Ant Colony Optimisation (hotel + 8 attractions)");
    string names[9] = {"Hotel", "Fort", "Museum", "Lake", "Temple", "Garden", "Market", "Palace", "Beach"};
    TN = 9;
    for (int i = 0; i < 9; i++) { CX[i] = rndR(0, 20); CY[i] = rndR(0, 20); }
    for (int i = 0; i < 9; i++) for (int j = 0; j < 9; j++) TD[i][j] = sqrt((CX[i] - CX[j]) * (CX[i] - CX[j]) + (CY[i] - CY[j]) * (CY[i] - CY[j]));
    vector<int> tour; vector<double> hist;
    double L = acoTSP(15, 80, 1, 3, 0.5, 50, tour, hist);
    cout << "Optimised itinerary:\n";
    for (size_t i = 0; i + 1 < tour.size(); i++)
        cout << "  " << i + 1 << ". " << pad(names[tour[i]], 8) << " -> " << pad(names[tour[i + 1]], 8) << " " << TD[tour[i]][tour[i + 1]] << " km\n";
    cout << "TOTAL DISTANCE = " << L << " km\n";
    vector<int> p(8); for (int i = 0; i < 8; i++) p[i] = i + 1;        // brute force all 8! tours (reference)
    double best = INF;
    do {
        double d = TD[0][p[0]];
        for (int i = 0; i + 1 < 8; i++) d += TD[p[i]][p[i + 1]];
        d += TD[p[7]][0];
        best = min(best, d);
    } while (next_permutation(p.begin(), p.end()));
    cout << "Brute-force optimum (8! tours) = " << best << " km\n";
}
// ===================================================================
//                              DRIVER
// ===================================================================
int main() {
    srand((unsigned)time(0));
    cout << fixed << setprecision(2);
    interactive = false;
    problem50();
    return 0;
}
