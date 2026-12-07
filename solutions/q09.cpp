/*
 * AI Lab - Practice Problem 9: Warehouse robot - Goal Stack Planning
 * ------------------------------------------------------------
 * Standalone solution extracted from q_ans.cpp.
 *
 * Compile : g++ -O2 -std=c++11 q09.cpp -o q09
 * Run     : ./q09          (Windows: q09.exe)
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

struct Action { string name; vector<string> pre, add, del; };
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
Action makeAct(string name, vector<string> pre, vector<string> add, vector<string> del) {
    Action a; a.name = name; a.pre = pre; a.add = add; a.del = del; return a;
}
struct Item { int kind; string x; vector<string> goals; };     // kind: 0 = GOALS (conjunction), 1 = GOAL, 2 = ACTION

void goalStack(vector<string> init, vector<string> goal, vector<Action>& acts) {
    set<string> state(init.begin(), init.end());
    vector<string> plan;
    vector<Item> st;
    Item top; top.kind = 0; top.goals = goal; st.push_back(top);
    for (int i = (int)goal.size() - 1; i >= 0; i--) { Item it; it.kind = 1; it.x = goal[i]; st.push_back(it); }
    while (!st.empty()) {
        Item cur = st.back(); st.pop_back();
        if (cur.kind == 0) {
            vector<string> uns;
            for (size_t i = 0; i < cur.goals.size(); i++) if (!state.count(cur.goals[i])) uns.push_back(cur.goals[i]);
            cout << "  pop GOALS (" << uns.size() << " unsatisfied)\n";
            if (!uns.empty()) {
                st.push_back(cur);                                    // re-check after sub-goals
                for (int i = (int)uns.size() - 1; i >= 0; i--) { Item it; it.kind = 1; it.x = uns[i]; st.push_back(it); }
            }
        } else if (cur.kind == 1) {
            if (state.count(cur.x)) continue;
            int best = -1, bestUnmet = 1000000;
            for (size_t a = 0; a < acts.size(); a++) {
                if (!has(acts[a].add, cur.x)) continue;
                int unmet = 0;
                for (size_t k = 0; k < acts[a].pre.size(); k++) if (!state.count(acts[a].pre[k])) unmet++;
                if (unmet < bestUnmet) { bestUnmet = unmet; best = a; }
            }
            if (best == -1) { cout << "  no action achieves " << cur.x << "\n"; return; }
            cout << "  pop GOAL " << cur.x << "  -> choose action " << acts[best].name << "\n";
            Item ai; ai.kind = 2; ai.x = acts[best].name; st.push_back(ai);
            if (!acts[best].pre.empty()) {
                Item gs; gs.kind = 0; gs.goals = acts[best].pre; st.push_back(gs);
                for (int i = (int)acts[best].pre.size() - 1; i >= 0; i--) { Item it; it.kind = 1; it.x = acts[best].pre[i]; st.push_back(it); }
            }
        } else {
            for (size_t a = 0; a < acts.size(); a++) {
                if (acts[a].name != cur.x) continue;
                for (size_t k = 0; k < acts[a].del.size(); k++) state.erase(acts[a].del[k]);
                for (size_t k = 0; k < acts[a].add.size(); k++) state.insert(acts[a].add[k]);
            }
            plan.push_back(cur.x);
            cout << "  >>> EXECUTE " << cur.x << "\n      state = ";
            for (set<string>::iterator it = state.begin(); it != state.end(); ++it) cout << *it << " ";
            cout << "\n";
        }
    }
    cout << "\nFINAL PLAN:\n";
    for (size_t i = 0; i < plan.size(); i++) cout << "  " << i + 1 << ". " << plan[i] << "\n";
}

void problem9() {
    banner(9, "Warehouse Robot Package Handling - Goal Stack Planning");
    string loc[3] = {"Home", "StorageA", "LoadingArea"};
    vector<Action> acts;
    for (int a = 0; a < 3; a++) for (int b = 0; b < 3; b++) if (a != b)
        acts.push_back(makeAct("Move(" + loc[a] + "," + loc[b] + ")", V("RobotAt(" + loc[a] + ")"), V("RobotAt(" + loc[b] + ")"), V("RobotAt(" + loc[a] + ")")));
    acts.push_back(makeAct("PickUp(Pkg,StorageA)", V("RobotAt(StorageA)", "PkgAt(StorageA)", "HandEmpty"), V("Holding(Pkg)"), V("PkgAt(StorageA)", "HandEmpty")));
    acts.push_back(makeAct("LoadOnVehicle(Pkg)", V("Holding(Pkg)", "RobotAt(LoadingArea)"), V("PkgOnVehicle", "HandEmpty"), V("Holding(Pkg)")));
    goalStack(V("RobotAt(Home)", "PkgAt(StorageA)", "HandEmpty"), V("PkgOnVehicle"), acts);
}
// ===================================================================
//                              DRIVER
// ===================================================================
int main() {
    srand((unsigned)time(0));
    cout << fixed << setprecision(2);
    interactive = false;
    problem9();
    return 0;
}
