/*
 * AI Lab - Practice Problem 12: Symposium - Partial Order Planning
 * ------------------------------------------------------------
 * Standalone solution extracted from q_ans.cpp.
 *
 * Compile : g++ -O2 -std=c++11 q12.cpp -o q12
 * Run     : ./q12          (Windows: q12.exe)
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

bool before(set<pair<string, string> >& order, string a, string b) {     // is a < b implied?
    vector<string> stack; stack.push_back(a);
    set<string> seen;
    while (!stack.empty()) {
        string x = stack.back(); stack.pop_back();
        for (set<pair<string, string> >::iterator it = order.begin(); it != order.end(); ++it) {
            if (it->first == x && !seen.count(it->second)) {
                if (it->second == b) return true;
                seen.insert(it->second); stack.push_back(it->second);
            }
        }
    }
    return false;
}
void problem12() {
    banner(12, "University Technical Symposium - Partial Order Planning");
    vector<Action> ops;
    ops.push_back(makeAct("BookVenue", V(), V("VenueBooked"), V()));
    ops.push_back(makeAct("ConfirmSpeaker", V("VenueBooked"), V("SpeakerConfirmed"), V()));
    ops.push_back(makeAct("DistributeInvitations", V("VenueBooked", "SpeakerConfirmed"), V("InvitationsSent"), V()));
    ops.push_back(makeAct("InstallEquipment", V("VenueBooked"), V("EquipmentInstalled"), V()));
    ops.push_back(makeAct("FinalEventPreparation", V("InvitationsSent", "EquipmentInstalled"), V("EventReady"), V()));
    vector<string> steps; steps.push_back("Start"); steps.push_back("Finish");
    map<string, Action> A;
    A["Start"] = makeAct("Start", V(), V(), V());
    A["Finish"] = makeAct("Finish", V("EventReady"), V(), V());
    set<pair<string, string> > order; order.insert(make_pair("Start", "Finish"));
    vector<vector<string> > links;
    vector<pair<string, string> > agenda;                       // (open precondition, step that needs it)
    agenda.push_back(make_pair("EventReady", "Finish"));
    size_t head = 0;
    while (head < agenda.size()) {
        string p = agenda[head].first, need = agenda[head].second; head++;
        string chosen = "", how = "existing step";
        for (size_t i = 0; i < steps.size(); i++)
            if (steps[i] != need && has(A[steps[i]].add, p) && !before(order, need, steps[i])) { chosen = steps[i]; break; }
        if (chosen == "") {
            for (size_t i = 0; i < ops.size(); i++) if (has(ops[i].add, p)) {
                chosen = ops[i].name; A[chosen] = ops[i]; steps.push_back(chosen); how = "NEW step";
                order.insert(make_pair("Start", chosen)); order.insert(make_pair(chosen, "Finish"));
                for (size_t k = 0; k < ops[i].pre.size(); k++) agenda.push_back(make_pair(ops[i].pre[k], chosen));
                break;
            }
        }
        vector<string> l; l.push_back(chosen); l.push_back(p); l.push_back(need); links.push_back(l);
        order.insert(make_pair(chosen, need));
        cout << "Open precondition '" << p << "' of " << pad(need, 22) << " -> achieved by " << chosen << " (" << how << ")\n";
    }
    vector<string> real;
    for (size_t i = 0; i < steps.size(); i++) if (steps[i] != "Start" && steps[i] != "Finish") real.push_back(steps[i]);
    cout << "\nCAUSAL LINKS (producer --condition--> consumer):\n";
    for (size_t i = 0; i < links.size(); i++) cout << "   " << links[i][0] << " --" << links[i][1] << "--> " << links[i][2] << "\n";
    cout << "\nORDERING CONSTRAINTS:\n";
    for (set<pair<string, string> >::iterator it = order.begin(); it != order.end(); ++it)
        if (it->first != "Start" && it->second != "Finish") cout << "   " << it->first << " < " << it->second << "\n";
    // stages: repeatedly take all steps whose predecessors are done (Kahn's algorithm)
    vector<string> done;
    int stage = 0;
    cout << "\nEXECUTION PLAN (steps in the same stage may run in parallel):\n";
    while (done.size() < real.size()) {
        vector<string> lvl;
        for (size_t i = 0; i < real.size(); i++) {
            if (has(done, real[i])) continue;
            bool ok = true;
            for (set<pair<string, string> >::iterator it = order.begin(); it != order.end(); ++it)
                if (it->second == real[i] && has(real, it->first) && !has(done, it->first)) ok = false;
            if (ok) lvl.push_back(real[i]);
        }
        sort(lvl.begin(), lvl.end());
        cout << "   Stage " << ++stage << ": ";
        for (size_t i = 0; i < lvl.size(); i++) { cout << lvl[i] << (i + 1 < lvl.size() ? ", " : ""); done.push_back(lvl[i]); }
        cout << "\n";
    }
}
// ===================================================================
//                              DRIVER
// ===================================================================
int main() {
    srand((unsigned)time(0));
    cout << fixed << setprecision(2);
    interactive = false;
    problem12();
    return 0;
}
