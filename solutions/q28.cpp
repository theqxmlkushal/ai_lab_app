/*
 * AI Lab - Practice Problem 28: Cloud task to VM - GA
 * ------------------------------------------------------------
 * Standalone solution extracted from q_ans.cpp.
 *
 * Compile : g++ -O2 -std=c++11 q28.cpp -o q28
 * Run     : ./q28          (Windows: q28.exe)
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

int VMT[20][2], VMC[10][2];                                           // task (cpu,mem), VM capacity (cpu,mem)
double vmCU[10], vmMU[10], vmOver, vmWaste, vmImb;
void vmInit() {
    for (int i = 0; i < 20; i++) { VMT[i][0] = rndI(2, 9); VMT[i][1] = rndI(2, 13); }
    for (int i = 0; i < 10; i++) { VMC[i][0] = rndI(14, 21); VMC[i][1] = rndI(20, 33); }
}
double vmEval(vector<int>& a) {
    double cpu[10] = {0}, mem[10] = {0};
    for (int t = 0; t < 20; t++) { cpu[a[t]] += VMT[t][0]; mem[a[t]] += VMT[t][1]; }
    vmOver = 0; double wsum = 0, mean = 0; int active = 0;
    double load[10];
    for (int v = 0; v < 10; v++) {
        vmCU[v] = cpu[v] / VMC[v][0]; vmMU[v] = mem[v] / VMC[v][1];
        vmOver += max(0.0, vmCU[v] - 1) + max(0.0, vmMU[v] - 1);
        if (cpu[v] > 0) { wsum += fabs(vmCU[v] - vmMU[v]); active++; }
        load[v] = (vmCU[v] + vmMU[v]) / 2; mean += load[v] / 10;
    }
    vmWaste = active ? wsum / active : 0;
    double var = 0;
    for (int v = 0; v < 10; v++) var += (load[v] - mean) * (load[v] - mean) / 10;
    vmImb = sqrt(var);
    return 1000 * vmOver + vmWaste + vmImb;
}
void vmReport(string title, vector<int>& a) {
    double c = vmEval(a);
    cout << "  " << title << ": cost=" << c << "  overload=" << vmOver << "  wastage=" << vmWaste << "  imbalance=" << vmImb << "\n";
    for (int v = 0; v < 10; v++) {
        cout << "     VM" << v << ": cpu " << vmCU[v] * 100 << "%  mem " << vmMU[v] * 100 << "%  tasks=";
        for (int t = 0; t < 20; t++) if (a[t] == v) cout << t << " ";
        cout << "\n";
    }
}
vector<int> toInts(vector<double>& g) { vector<int> a(g.size()); for (size_t i = 0; i < g.size(); i++) a[i] = (int)g[i]; return a; }

// PROBLEM 28: Cloud task -> VM allocation - GA
// ===================================================================
double fit28(vector<double>& g) { vector<int> a = toInts(g); return vmEval(a); }
void problem28() {
    banner(28, "Cloud Task-to-VM Allocation - Genetic Algorithm");
    vmInit();
    vector<int> before(20); for (int t = 0; t < 20; t++) before[t] = t % 10;       // round-robin baseline
    gaSetInt(20, 10); gaFit = fit28; gaMin = true;
    vector<double> best, hist;
    runGA(150, 300, 0.5, best, hist);
    vmReport("BEFORE (round-robin)", before); cout << "\n";
    vector<int> a = toInts(best); vmReport("AFTER  (GA optimised)", a);
}
// ===================================================================
//                              DRIVER
// ===================================================================
int main() {
    srand((unsigned)time(0));
    cout << fixed << setprecision(2);
    interactive = false;
    problem28();
    return 0;
}
