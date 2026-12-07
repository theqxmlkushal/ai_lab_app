/*
 * AI Lab - Practice Problem 15: Classroom allocation - CSP
 * ------------------------------------------------------------
 * Standalone solution extracted from q_ans.cpp.
 *
 * Compile : g++ -O2 -std=c++11 q15.cpp -o q15
 * Run     : ./q15          (Windows: q15.exe)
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

bool allocate15(int ncs[6], vector<int>& rooms) {
    cspInit(6, 15);
    for (int c = 0; c < 6; c++) for (size_t r = 0; r < rooms.size(); r++) if (rooms[r] >= ncs[c]) dom[c].push_back(r);
    for (int a = 0; a < 6; a++) for (int b = a + 1; b < 6; b++) neq.push_back(make_pair(a, b));     // one course per room
    return cspSolve();
}
void problem15() {
    banner(15, "Classroom Allocation - CSP");
    int courses[6] = {40, 25, 60, 30, 50, 20};
    vector<int> rooms; int rc[5] = {30, 45, 65, 55, 25};
    for (int i = 0; i < 5; i++) rooms.push_back(rc[i]);
    bool ok = allocate15(courses, rooms);
    if (!ok) {
        cout << "With 5 rooms and 6 simultaneous courses NO allocation exists (pigeonhole).\nAdding a 6th room R6 (capacity 35) and solving again...\n";
        rooms.push_back(35);
        ok = allocate15(courses, rooms);
    }
    if (!ok) { cout << "No valid allocation\n"; return; }
    printRow(V("Course", "Students", "Room", "Capacity"));
    for (int c = 0; c < 6; c++) printRow(V("C" + Si(c + 1), Si(courses[c]), "R" + Si(asg[c] + 1), Si(rooms[asg[c]])));
    cout << "\nValid allocation found (" << cspNodes << " search nodes).\n";
}
// ===================================================================
//                              DRIVER
// ===================================================================
int main() {
    srand((unsigned)time(0));
    cout << fixed << setprecision(2);
    interactive = false;
    problem15();
    return 0;
}
