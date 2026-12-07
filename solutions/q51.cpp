/*
 * AI Lab - Practice Problem 51: Job sequencing - ACO
 * ------------------------------------------------------------
 * Standalone solution extracted from q_ans.cpp.
 *
 * Compile : g++ -O2 -std=c++11 q51.cpp -o q51
 * Run     : ./q51          (Windows: q51.exe)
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

int PT51[10][5];
double makespan51(vector<int>& seq) {                                 // flow-shop completion time
    double C[5] = {0, 0, 0, 0, 0};
    for (size_t i = 0; i < seq.size(); i++) {
        double prev = 0;
        for (int m = 0; m < 5; m++) { C[m] = max(C[m], prev) + PT51[seq[i]][m]; prev = C[m]; }
    }
    return C[4];
}
void problem51() {
    banner(51, "Production Job Sequencing - Ant Colony Optimisation (10 jobs, 5 machines)");
    int n = 10;
    for (int j = 0; j < n; j++) for (int m = 0; m < 5; m++) PT51[j][m] = (rnd() < 0.25) ? 0 : rndI(1, 8);   // 0 = machine not needed
    for (int j = 0; j < n; j++) if (PT51[j][0] == 0) PT51[j][0] = 1;
    int prec[5][2] = {{0,3},{1,4},{2,5},{3,8},{6,9}};                   // job a must come before job b
    cout << "Processing-time matrix (jobs x machines):\n";
    for (int j = 0; j < n; j++) { cout << "  J" << j << ":"; for (int m = 0; m < 5; m++) cout << " " << PT51[j][m]; cout << "\n"; }
    double tau[11][10], eta[10];
    for (int i = 0; i <= n; i++) for (int j = 0; j < n; j++) tau[i][j] = 1;
    for (int j = 0; j < n; j++) { int s = 0; for (int m = 0; m < 5; m++) s += PT51[j][m]; eta[j] = 1.0 / s; }
    vector<int> best; double bl = INF;
    for (int it = 0; it < 60; it++) {
        vector<vector<int> > seqs; vector<double> lens;
        for (int a = 0; a < 15; a++) {
            vector<int> seq; vector<bool> done(n, false); int prev = n;
            while ((int)seq.size() < n) {
                vector<int> cand; vector<double> w;
                for (int j = 0; j < n; j++) {
                    if (done[j]) continue;
                    bool ready = true;
                    for (int p = 0; p < 5; p++) if (prec[p][1] == j && !done[prec[p][0]]) ready = false;   // predecessors finished?
                    if (ready) { cand.push_back(j); w.push_back(tau[prev][j] * eta[j] * eta[j]); }
                }
                int j = cand[pickWeighted(w)];
                seq.push_back(j); done[j] = true; prev = j;
            }
            double L = makespan51(seq);
            seqs.push_back(seq); lens.push_back(L);
            if (L < bl) { bl = L; best = seq; }
        }
        for (int i = 0; i <= n; i++) for (int j = 0; j < n; j++) tau[i][j] *= 0.6;
        for (size_t s = 0; s < seqs.size(); s++) {
            int p = n;
            for (int k = 0; k < n; k++) { tau[p][seqs[s][k]] += 20.0 / lens[s]; p = seqs[s][k]; }
        }
    }
    vector<int> base(n); for (int i = 0; i < n; i++) base[i] = i;
    cout << "Precedence (a before b): 0<3 1<4 2<5 3<8 6<9\nBaseline sequence 0..9 makespan: " << makespan51(base) << "\nACO sequence :";
    for (int i = 0; i < n; i++) cout << " " << best[i];
    cout << "\nMINIMUM COMPLETION TIME = " << bl << "\n";
}
// ===================================================================
//                              DRIVER
// ===================================================================
int main() {
    srand((unsigned)time(0));
    cout << fixed << setprecision(2);
    interactive = false;
    problem51();
    return 0;
}
