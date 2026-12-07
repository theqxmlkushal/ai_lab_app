/*
 * AI Lab - Practice Problem 53: EV route with charging - ACO
 * ------------------------------------------------------------
 * Standalone solution extracted from q_ans.cpp.
 *
 * Compile : g++ -O2 -std=c++11 q53.cpp -o q53
 * Run     : ./q53          (Windows: q53.exe)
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

string N53[9] = {"Start", "A", "B", "C", "D", "S1", "S2", "S3", "Dest"};
double DI53[9][9], EN53[9][9];
double BATT53 = 30, CHG53 = 10;
double refCost53 = INF; vector<int> refPath53, refChg53;
double cost53(vector<int>& path, int charges) {
    double d = 0; for (size_t i = 0; i + 1 < path.size(); i++) d += DI53[path[i]][path[i + 1]];
    return d + CHG53 * charges;
}
void dfs53(int u, double b, vector<int>& path, vector<int>& ch) {     // exhaustive search (reference)
    if (u == 8) { double c = cost53(path, ch.size()); if (c < refCost53) { refCost53 = c; refPath53 = path; refChg53 = ch; } return; }
    for (int v = 0; v < 9; v++) {
        if (DI53[u][v] == 0 || find(path.begin(), path.end(), v) != path.end() || EN53[u][v] > b + 1e-9) continue;
        double nb = b - EN53[u][v];
        bool station = (v >= 5 && v <= 7);
        path.push_back(v);
        if (station) { bool charged = nb < BATT53; if (charged) ch.push_back(v); dfs53(v, BATT53, path, ch); if (charged) ch.pop_back(); }
        else dfs53(v, nb, path, ch);
        path.pop_back();
    }
}
void problem53() {
    banner(53, "Electric Vehicle Route Planning with Charging Stations - Ant Colony Optimisation");
    double r[15][4] = {{0,1,40,10},{0,2,55,14},{1,3,50,13},{1,5,30,7},{2,5,25,6.5},{2,4,60,16},{5,3,40,10},{5,6,45,11},
                       {3,8,70,18},{3,6,35,9},{6,8,50,13},{4,7,30,8},{7,8,45,11},{4,8,85,22},{1,2,35,9}};
    for (int i = 0; i < 9; i++) for (int j = 0; j < 9; j++) { DI53[i][j] = 0; EN53[i][j] = 0; }
    for (int i = 0; i < 15; i++) {
        int u = (int)r[i][0], v = (int)r[i][1];
        DI53[u][v] = DI53[v][u] = r[i][2]; EN53[u][v] = EN53[v][u] = r[i][3];
    }
    double tau[9][9];
    for (int i = 0; i < 9; i++) for (int j = 0; j < 9; j++) tau[i][j] = 1;
    vector<int> best, bestCh; double bc = INF;
    for (int it = 0; it < 60; it++) {
        vector<vector<int> > sols; vector<double> costs;
        for (int a = 0; a < 20; a++) {
            int u = 0; double b = BATT53; vector<int> path, chg; path.push_back(0); bool dead = false;
            while (u != 8) {
                vector<int> cand; vector<double> w;
                for (int v = 0; v < 9; v++) {
                    if (DI53[u][v] == 0 || find(path.begin(), path.end(), v) != path.end() || EN53[u][v] > b + 1e-9) continue;   // battery constraint
                    cand.push_back(v); w.push_back(tau[u][v] * pow(1.0 / DI53[u][v], 2));
                }
                if (cand.empty()) { dead = true; break; }
                int v = cand[pickWeighted(w)];
                b -= EN53[u][v]; u = v; path.push_back(u);
                if (u >= 5 && u <= 7) { if (b < BATT53) chg.push_back(u); b = BATT53; }                                   // recharge to full
            }
            if (dead) continue;
            double c = cost53(path, chg.size());
            sols.push_back(path); costs.push_back(c);
            if (c < bc) { bc = c; best = path; bestCh = chg; }
        }
        for (int i = 0; i < 9; i++) for (int j = 0; j < 9; j++) tau[i][j] *= 0.6;
        for (size_t s = 0; s < sols.size(); s++)
            for (size_t k = 0; k + 1 < sols[s].size(); k++) { int x = sols[s][k], y = sols[s][k + 1]; tau[x][y] += 100.0 / costs[s]; tau[y][x] += 100.0 / costs[s]; }
    }
    refCost53 = INF; vector<int> p0, c0; p0.push_back(0);
    dfs53(0, BATT53, p0, c0);
    cout << "Battery " << BATT53 << " kWh, each charging stop = " << CHG53 << " km-equivalent. Stations: S1 S2 S3\n";
    cout << "ACO route     : "; for (size_t i = 0; i < best.size(); i++) cout << (i ? " -> " : "") << N53[best[i]];
    cout << " | charging stops: " << bestCh.size() << " | cost = " << bc << "\n";
    cout << "Exhaustive ref: "; for (size_t i = 0; i < refPath53.size(); i++) cout << (i ? " -> " : "") << N53[refPath53[i]];
    cout << " | charging stops: " << refChg53.size() << " | cost = " << refCost53 << "\n";
}
// ===================================================================
//                              DRIVER
// ===================================================================
int main() {
    srand((unsigned)time(0));
    cout << fixed << setprecision(2);
    interactive = false;
    problem53();
    return 0;
}
