/*
 * AI Lab - Practice Problem 47: Delivery route (TSP) - ACO
 * ------------------------------------------------------------
 * Standalone solution extracted from q_ans.cpp.
 *
 * Compile : g++ -O2 -std=c++11 q47.cpp -o q47
 * Run     : ./q47          (Windows: q47.exe)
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

void problem47() {
    banner(47, "Delivery Route Optimisation - Ant Colony Optimisation (warehouse + 10 customers)");
    TN = 11; CX[0] = 50; CY[0] = 50;
    for (int i = 1; i < 11; i++) { CX[i] = rndR(0, 100); CY[i] = rndR(0, 100); }
    cout << "Distance matrix (rounded):\n";
    for (int i = 0; i < TN; i++) {
        cout << "  ";
        for (int j = 0; j < TN; j++) {
            TD[i][j] = sqrt((CX[i] - CX[j]) * (CX[i] - CX[j]) + (CY[i] - CY[j]) * (CY[i] - CY[j]));
            cout << setw(4) << (int)floor(TD[i][j] + 0.5);
        }
        cout << "\n";
    }
    vector<int> tour; vector<double> hist;
    double L = acoTSP(8, 60, 1, 2, 0.5, 100, tour, hist);
    cout << "\nParameters: ants=8, iterations=60, alpha=1, beta=2, evaporation rho=0.5, Q=100\nBest route  : ";
    for (size_t i = 0; i < tour.size(); i++) { if (i) cout << " -> "; if (tour[i] == 0) cout << "W"; else cout << tour[i]; }
    cout << "\nMinimum distance = " << L << "   (initial best " << hist[0] << ")\n";
}
// ===================================================================
//                              DRIVER
// ===================================================================
int main() {
    srand((unsigned)time(0));
    cout << fixed << setprecision(2);
    interactive = false;
    problem47();
    return 0;
}
