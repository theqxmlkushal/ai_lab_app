/*
 * AI Lab - Practice Problem 58: Exam timetable - ACO
 * ------------------------------------------------------------
 * Standalone solution extracted from q_ans.cpp.
 *
 * Compile : g++ -O2 -std=c++11 q58.cpp -o q58
 * Run     : ./q58          (Windows: q58.exe)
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

vector<string> V(string a = "", string b = "", string c = "", string d = "", string e = "", string f = "") {
    vector<string> v;
    if (a != "") v.push_back(a);
    if (b != "") v.push_back(b);
    if (c != "") v.push_back(c);
    if (d != "") v.push_back(d);
    if (e != "") v.push_back(e);
    if (f != "") v.push_back(f);
    return v;
}

void problem58() {
    banner(58, "Examination Timetable Optimisation - Ant Colony Optimisation");
    int n = 8, slots = 5;
    bool conf[8][8]; int deg[8] = {0};
    for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) conf[i][j] = false;
    for (int i = 0; i < n; i++) for (int j = i + 1; j < n; j++) if (rnd() < 0.45) { conf[i][j] = conf[j][i] = true; deg[i]++; deg[j]++; }
    double tau[8][5];
    for (int i = 0; i < n; i++) for (int t = 0; t < slots; t++) tau[i][t] = 1;
    vector<int> best; int bf = 1000000;
    for (int it = 0; it < 60 && bf > 0; it++) {
        vector<vector<int> > sols; vector<int> fs;
        for (int a = 0; a < 15; a++) {
            vector<int> order(n); for (int i = 0; i < n; i++) order[i] = i;
            for (int i = n - 1; i > 0; i--) swap(order[i], order[rand() % (i + 1)]);          // random tie-break ...
            for (int i = 0; i < n; i++) for (int j = i + 1; j < n; j++) if (deg[order[j]] > deg[order[i]]) swap(order[i], order[j]);   // ... most-constrained first
            vector<int> sl(n, -1);
            for (int k = 0; k < n; k++) {
                int s = order[k];
                vector<double> w;
                for (int t = 0; t < slots; t++) {
                    int c = 0; for (int o = 0; o < n; o++) if (conf[s][o] && sl[o] == t) c++;
                    w.push_back(tau[s][t] * pow(1.0 / (1 + 10 * c), 2));
                }
                sl[s] = pickWeighted(w);
            }
            int f = 0; for (int i = 0; i < n; i++) for (int j = i + 1; j < n; j++) if (conf[i][j] && sl[i] == sl[j]) f++;
            sols.push_back(sl); fs.push_back(f);
            if (f < bf) { bf = f; best = sl; }
        }
        for (int i = 0; i < n; i++) for (int t = 0; t < slots; t++) tau[i][t] *= 0.7;
        for (size_t s = 0; s < sols.size(); s++) for (int i = 0; i < n; i++) tau[i][sols[s][i]] += 1.0 / (1 + fs[s]);
    }
    cout << "Conflicting pairs:";
    for (int i = 0; i < n; i++) for (int j = i + 1; j < n; j++) if (conf[i][j]) cout << " (" << i + 1 << "," << j + 1 << ")";
    cout << "\n";
    printRow(V("Subject", "Slot"));
    for (int i = 0; i < n; i++) printRow(V("Sub" + Si(i + 1), Si(best[i] + 1)));
    cout << "\nConflicts (same-slot pairs with common students) = " << bf << "\n";
}
// ===================================================================
//                              DRIVER
// ===================================================================
int main() {
    srand((unsigned)time(0));
    cout << fixed << setprecision(2);
    interactive = false;
    problem58();
    return 0;
}
