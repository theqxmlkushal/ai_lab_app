/*
 * AI Lab - Practice Problem 61: Timetable - DFS backtracking
 * ------------------------------------------------------------
 * Standalone solution extracted from q_ans.cpp.
 *
 * Compile : g++ -O2 -std=c++11 q61.cpp -o q61
 * Run     : ./q61          (Windows: q61.exe)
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

int TTFAC[5] = {0, 1, 0, 2, 1}, TTGRP[5] = {1, 1, 2, 2, 3};          // problem 62

string TTN[5] = {"AI", "CN", "DBMS", "OS", "ML"};
string TTFN[3] = {"Faculty A", "Faculty B", "Faculty C"};
int ttSlot[5], ttRoom[5];
long long ttNodes = 0;
bool ttOk(int c, int s, int r) {
    for (int o = 0; o < c; o++)
        if (ttSlot[o] == s && (TTFAC[o] == TTFAC[c] || TTGRP[o] == TTGRP[c] || ttRoom[o] == r)) return false;
    return true;
}
bool ttDfs(int i) {
    ttNodes++;
    if (i == 5) return true;
    for (int s = 1; s <= 4; s++) for (int r = 1; r <= 3; r++) {
        if (ttOk(i, s, r)) {
            ttSlot[i] = s; ttRoom[i] = r;
            if (ttDfs(i + 1)) return true;                       // else backtrack
        }
    }
    return false;
}
void problem61() {
    banner(61, "College Timetable Generator - DFS with backtracking");
    bool ok = ttDfs(0);
    if (!ok) { cout << "No timetable\n"; return; }
    printRow(V("Course", "Faculty", "Group", "Slot", "Room"));
    for (int c = 0; c < 5; c++) printRow(V(TTN[c], TTFN[TTFAC[c]], "Group " + Si(TTGRP[c]), Si(ttSlot[c]), "Room " + Si(ttRoom[c])));
    cout << "\nValid timetable found after visiting " << ttNodes << " search nodes.\n";
}
// ===================================================================
//                              DRIVER
// ===================================================================
int main() {
    srand((unsigned)time(0));
    cout << fixed << setprecision(2);
    interactive = false;
    problem61();
    return 0;
}
