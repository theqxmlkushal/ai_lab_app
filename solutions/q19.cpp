/*
 * AI Lab - Practice Problem 19: Job scheduling - CSP
 * ------------------------------------------------------------
 * Standalone solution extracted from q_ans.cpp.
 *
 * Compile : g++ -O2 -std=c++11 q19.cpp -o q19
 * Run     : ./q19          (Windows: q19.exe)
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

int cspId = 0, NV = 0;
vector<vector<int> > dom;
vector<int> asg;
vector<pair<int, int> > neq;
long long cspNodes = 0, cspLimit = 0;

void cspInit(int nv, int id) {
    NV = nv; cspId = id;
    dom.assign(nv, vector<int>()); asg.assign(nv, -1);
    neq.clear(); cspNodes = 0; cspLimit = 0;
}
void rangeDomain(int v, int lo, int hi) { for (int x = lo; x <= hi; x++) dom[v].push_back(x); }

// ---- data of the individual CSP problems (globals so cspOk can see them) ----
int NEED16[3] = {2, 3, 3};                    // problem 16
int FDEP[5] = {6, 9, 11, 14, 17}, FARR[5] = {10, 13, 16, 18, 21};   // problem 18
struct Crew { int pilot, c1, c2; };
vector<Crew> CREW[5];
int MAXDUTY[10] = {9, 8, 9, 8, 8, 8, 8, 8, 8, 8};
int JMACH[9], JDUR[9];                        // problem 19  (variable v = job*3 + op)
int DEM20[10] = {20, 35, 15, 40, 25, 30, 10, 45, 20, 35};            // problem 20
int WIN20[10][2] = {{8,12},{9,14},{8,11},{10,16},{12,18},{8,13},{14,20},{9,15},{13,19},{11,17}};
int CAP20[5] = {70, 60, 60, 50, 60}, SHIFT20[5][2] = {{8,16},{8,16},{10,18},{12,20},{8,20}};
int TTFAC[5] = {0, 1, 0, 2, 1}, TTGRP[5] = {1, 1, 2, 2, 3};          // problem 62

bool check18(int v) {
    // no double booking on overlapping flights
    for (int o = 0; o < 5; o++) {
        if (o == v || asg[o] == -1) continue;
        if (FDEP[v] < FARR[o] && FDEP[o] < FARR[v]) {
            Crew a = CREW[v][asg[v]], b = CREW[o][asg[o]];
            if (a.pilot == b.pilot || a.pilot == b.c1 || a.pilot == b.c2) return false;
            if (a.c1 == b.pilot || a.c1 == b.c1 || a.c1 == b.c2) return false;
            if (a.c2 == b.pilot || a.c2 == b.c1 || a.c2 == b.c2) return false;
        }
    }
    // duty-hour limit
    int hrs[10] = {0};
    for (int f = 0; f < 5; f++) {
        if (asg[f] == -1) continue;
        Crew c = CREW[f][asg[f]];
        int d = FARR[f] - FDEP[f];
        hrs[c.pilot] += d; hrs[c.c1] += d; hrs[c.c2] += d;
    }
    for (int i = 0; i < 10; i++) if (hrs[i] > MAXDUTY[i]) return false;
    return true;
}
bool check19(int v) {
    for (int o = 0; o < 9; o++) {
        if (o == v || asg[o] == -1) continue;
        if (o / 3 == v / 3) {                                   // same job: operations in order
            if (o == v + 1 && asg[o] < asg[v] + JDUR[v]) return false;
            if (o == v - 1 && asg[v] < asg[o] + JDUR[o]) return false;
        } else if (JMACH[o] == JMACH[v]) {                      // same machine: no overlap
            if (!(asg[v] + JDUR[v] <= asg[o] || asg[o] + JDUR[o] <= asg[v])) return false;
        }
    }
    return true;
}
bool check20(int v) {
    int veh = asg[v], load = 0;
    vector<pair<int, int> > stops;                              // (deadline, location)
    for (int l = 0; l < 10; l++) if (asg[l] == veh) { load += DEM20[l]; stops.push_back(make_pair(WIN20[l][1], l)); }
    if (load > CAP20[veh]) return false;
    sort(stops.begin(), stops.end());                           // earliest deadline first
    int t = SHIFT20[veh][0];
    for (size_t i = 0; i < stops.size(); i++) {
        int l = stops[i].second;
        int start = max(t, WIN20[l][0]);
        if (start + 1 > min(WIN20[l][1], SHIFT20[veh][1])) return false;
        t = start + 1;
    }
    return true;
}
bool check16() {
    for (int sh = 0; sh < 3; sh++) {
        int have = 0, can = 0;
        for (int e = 0; e < NV; e++) {
            if (asg[e] == sh) have++;
            else if (asg[e] == -1 && find(dom[e].begin(), dom[e].end(), sh) != dom[e].end()) can++;
        }
        if (have + can < NEED16[sh]) return false;              // impossible to reach the minimum
    }
    return true;
}
bool check62(int v) {
    for (int o = 0; o < 5; o++) {
        if (o == v || asg[o] == -1) continue;
        if (asg[o] / 3 == asg[v] / 3)                           // same slot
            if (TTFAC[o] == TTFAC[v] || TTGRP[o] == TTGRP[v] || asg[o] % 3 == asg[v] % 3) return false;
    }
    return true;
}

bool cspOk(int v, int val) {
    for (size_t i = 0; i < neq.size(); i++) {
        int a = neq[i].first, b = neq[i].second;
        if (a == v && asg[b] != -1 && asg[b] == val) return false;
        if (b == v && asg[a] != -1 && asg[a] == val) return false;
    }
    asg[v] = val;
    bool good = true;
    if (cspId == 16) good = check16();
    else if (cspId == 18) good = check18(v);
    else if (cspId == 19) good = check19(v);
    else if (cspId == 20) good = check20(v);
    else if (cspId == 21) { for (int o = 0; o < NV; o++) if (o != v && asg[o] != -1 && (asg[o] & val) != 0) good = false; }
    else if (cspId == 22) { for (int o = 0; o < NV; o++) if (o != v && asg[o] != -1 && abs(asg[o] - val) == abs(o - v)) good = false; }
    else if (cspId == 62) good = check62(v);
    asg[v] = -1;
    return good;
}
bool cspSolve() {
    int best = -1;
    vector<int> bestVals;
    for (int v = 0; v < NV; v++) {                              // MRV: variable with fewest legal values
        if (asg[v] != -1) continue;
        vector<int> vals;
        for (size_t i = 0; i < dom[v].size(); i++) if (cspOk(v, dom[v][i])) vals.push_back(dom[v][i]);
        if (vals.empty()) return false;                         // forward-check failure
        if (best == -1 || vals.size() < bestVals.size()) { best = v; bestVals = vals; }
    }
    if (best == -1) return true;                                // all assigned
    if (cspLimit && cspNodes > cspLimit) return false;
    cspNodes++;
    for (size_t i = 0; i < bestVals.size(); i++) {
        asg[best] = bestVals[i];
        if (cspSolve()) return true;
        asg[best] = -1;
    }
    return false;
}

void problem19() {
    banner(19, "Manufacturing Job Scheduling - CSP");
    int mach[3][3] = {{0,1,2},{1,2,0},{2,0,1}};                 // machine of op k of job j (M1=0,M2=1,M3=2)
    int dur[3][3] = {{3,2,2},{2,1,4},{3,2,3}};
    for (int j = 0; j < 3; j++) for (int k = 0; k < 3; k++) { JMACH[j * 3 + k] = mach[j][k]; JDUR[j * 3 + k] = dur[j][k]; }
    int lb = 0, total = 0, msum[3] = {0, 0, 0};
    for (int j = 0; j < 3; j++) { int s = 0; for (int k = 0; k < 3; k++) { s += dur[j][k]; msum[mach[j][k]] += dur[j][k]; total += dur[j][k]; } lb = max(lb, s); }
    for (int m = 0; m < 3; m++) lb = max(lb, msum[m]);
    bool ok = false; int H = lb;
    for (int tryH = lb; tryH <= lb + 6 && !ok; tryH++) {
        H = (tryH == lb + 6) ? total : tryH;                    // last try: loose horizon
        cspInit(9, 19);
        cspLimit = 20000;
        for (int v = 0; v < 9; v++) rangeDomain(v, 0, H - JDUR[v]);
        ok = cspSolve();
    }
    if (!ok) { cout << "No schedule found\n"; return; }
    cout << "Lower bound on makespan = " << lb << "; schedule found with horizon " << H << "\n";
    printRow(V("Operation", "Machine", "Start", "End"));
    int mk = 0;
    for (int v = 0; v < 9; v++) {
        printRow(V("J" + Si(v / 3 + 1) + "-op" + Si(v % 3 + 1), "M" + Si(JMACH[v] + 1), Si(asg[v]), Si(asg[v] + JDUR[v])));
        mk = max(mk, asg[v] + JDUR[v]);
    }
    cout << "Makespan = " << mk << "\n";
    for (int m = 0; m < 3; m++) {
        string line(mk, '.');
        for (int v = 0; v < 9; v++) if (JMACH[v] == m) for (int t = asg[v]; t < asg[v] + JDUR[v]; t++) line[t] = '1' + v / 3;
        cout << "  M" << m + 1 << ": " << line << "\n";
    }
}
// ===================================================================
//                              DRIVER
// ===================================================================
int main() {
    srand((unsigned)time(0));
    cout << fixed << setprecision(2);
    interactive = false;
    problem19();
    return 0;
}
