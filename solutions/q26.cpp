/*
 * AI Lab - Practice Problem 26: EV delivery energy - GA
 * ------------------------------------------------------------
 * Standalone solution extracted from q_ans.cpp.
 *
 * Compile : g++ -O2 -std=c++11 q26.cpp -o q26
 * Run     : ./q26          (Windows: q26.exe)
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

// ---- electric-vehicle routing (GA #26 and PSO #36) ----
double EVX[30], EVY[30], EVD[30], DEPX = 50, DEPY = 50;
int EV_NVEH = 10, EV_CAP = 40;
double EV_BATT = 60, EV_E0 = 0.25, EV_E1 = 0.01;
void evInit() { for (int i = 0; i < 30; i++) { EVX[i] = rndR(0, 100); EVY[i] = rndR(0, 100); EVD[i] = rndI(2, 8); } }
double evRouteEnergy(vector<int>& route) {                            // heavier load = more energy per km
    double load = 0; for (size_t i = 0; i < route.size(); i++) load += EVD[route[i]];
    double px = DEPX, py = DEPY, e = 0;
    for (size_t i = 0; i < route.size(); i++) {
        int c = route[i];
        e += sqrt((px - EVX[c]) * (px - EVX[c]) + (py - EVY[c]) * (py - EVY[c])) * (EV_E0 + EV_E1 * load);
        load -= EVD[c]; px = EVX[c]; py = EVY[c];
    }
    return e + sqrt((px - DEPX) * (px - DEPX) + (py - DEPY) * (py - DEPY)) * EV_E0;
}
vector<vector<int> > evDecode(vector<int>& perm) {                    // walk the order; start a new vehicle when load/battery exceeded
    vector<vector<int> > routes(1);
    for (size_t i = 0; i < perm.size(); i++) {
        vector<int> trial = routes.back(); trial.push_back(perm[i]);
        double load = 0; for (size_t k = 0; k < trial.size(); k++) load += EVD[trial[k]];
        if (load <= EV_CAP && evRouteEnergy(trial) <= EV_BATT) routes.back() = trial;
        else { vector<int> nr; nr.push_back(perm[i]); routes.push_back(nr); }
    }
    return routes;
}
double evCost(vector<int>& perm) {
    vector<vector<int> > r = evDecode(perm);
    double e = 0; for (size_t i = 0; i < r.size(); i++) e += evRouteEnergy(r[i]);
    return e + 500 * max(0, (int)r.size() - EV_NVEH);
}
void evPrint(vector<int>& perm) {
    vector<vector<int> > r = evDecode(perm);
    double tot = 0;
    cout << "  Vehicles used: " << r.size() << " / " << EV_NVEH << "\n";
    for (size_t i = 0; i < r.size(); i++) {
        double load = 0; for (size_t k = 0; k < r[i].size(); k++) load += EVD[r[i][k]];
        cout << "   Vehicle " << i + 1 << ": Depot";
        for (size_t k = 0; k < r[i].size(); k++) cout << " -> C" << r[i][k];
        double e = evRouteEnergy(r[i]); tot += e;
        cout << " -> Depot | load=" << load << "/" << EV_CAP << " | energy=" << e << "/" << EV_BATT << " kWh\n";
    }
    cout << "  TOTAL ENERGY = " << tot << " kWh\n";
}

vector<int> toInts(vector<double>& g) { vector<int> a(g.size()); for (size_t i = 0; i < g.size(); i++) a[i] = (int)g[i]; return a; }

double fit26(vector<double>& g) { vector<int> p = toInts(g); return evCost(p); }
void problem26() {
    banner(26, "Electric Vehicle Delivery Energy Minimisation - Genetic Algorithm");
    evInit();
    cout << "10 EVs, 30 customers, load capacity " << EV_CAP << ", battery " << EV_BATT << " kWh\n";
    gaSetPerm(30); gaFit = fit26; gaMin = true;
    vector<double> best, hist;
    runGA(120, 250, 0.4, best, hist);
    showHist(hist);
    cout << "\nOPTIMISED PLAN\n";
    vector<int> p = toInts(best); evPrint(p);
}
// ===================================================================
//                              DRIVER
// ===================================================================
int main() {
    srand((unsigned)time(0));
    cout << fixed << setprecision(2);
    interactive = false;
    problem26();
    return 0;
}
