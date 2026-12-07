/*
 * AI Lab - Practice Problem 25: Exam timetable - GA
 * ------------------------------------------------------------
 * Standalone solution extracted from q_ans.cpp.
 *
 * Compile : g++ -O2 -std=c++11 q25.cpp -o q25
 * Run     : ./q25          (Windows: q25.exe)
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

bool CONF25[10][10];
double fit25(vector<double>& g) {
    int per = 3, days = 5;
    double pen = 0;
    for (int i = 0; i < 10; i++) for (int j = i + 1; j < 10; j++) {
        if (!CONF25[i][j]) continue;
        int a = (int)g[i], b = (int)g[j];
        if (a == b) pen += 1000;                                      // hard: same slot
        else if (a / per == b / per) { pen += 20; if (abs(a - b) == 1) pen += 5; }   // soft: same day / back-to-back
    }
    double load[5] = {0, 0, 0, 0, 0};
    for (int i = 0; i < 10; i++) load[(int)g[i] / per]++;
    double mean = 2, var = 0;
    for (int d = 0; d < days; d++) var += (load[d] - mean) * (load[d] - mean) / days;
    return pen + 3 * var;
}
void problem25() {
    banner(25, "Examination Timetable Optimisation - Genetic Algorithm");
    for (int i = 0; i < 10; i++) for (int j = i + 1; j < 10; j++) CONF25[i][j] = (rnd() < 0.35);
    gaSetInt(10, 15); gaFit = fit25; gaMin = true;                    // gene = slot 0..14 (5 days x 3 slots)
    vector<double> best, hist;
    double bf = runGA(150, 250, 0.4, best, hist);
    int hard = 0;
    printRow(V("Subject", "Day", "Slot"));
    for (int i = 0; i < 10; i++) printRow(V("Sub" + Si(i + 1), Si((int)best[i] / 3 + 1), Si((int)best[i] % 3 + 1)));
    for (int i = 0; i < 10; i++) for (int j = i + 1; j < 10; j++) if (CONF25[i][j] && best[i] == best[j]) hard++;
    cout << "\nHard conflicts (same slot) = " << hard << "   total penalty = " << bf << "\n";
    cout << (hard == 0 ? "CONFLICT-FREE timetable\n" : "minimum-conflict timetable\n");
}
// ===================================================================
//                              DRIVER
// ===================================================================
int main() {
    srand((unsigned)time(0));
    cout << fixed << setprecision(2);
    interactive = false;
    problem25();
    return 0;
}
