/*
 * AI Lab - Practice Problem 2: Connect-3 - Minimax + Alpha-Beta
 * ------------------------------------------------------------
 * Standalone solution extracted from q_ans.cpp.
 *
 * Compile : g++ -O2 -std=c++11 q02.cpp -o q02
 * Run     : ./q02          (Windows: q02.exe)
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

struct Board { char c[4][4]; };            // c[0][*] = bottom row
int lines3[40][6], nLines3 = 0;
long long nodes3 = 0;
void buildLines3() {
    nLines3 = 0;
    int dR[4] = {0, 1, 1, 1}, dC[4] = {1, 0, 1, -1};
    for (int r = 0; r < 4; r++) for (int c = 0; c < 4; c++) for (int d = 0; d < 4; d++) {
        int r2 = r + 2 * dR[d], c2 = c + 2 * dC[d];
        if (r2 < 0 || r2 > 3 || c2 < 0 || c2 > 3) continue;
        for (int k = 0; k < 3; k++) { lines3[nLines3][2 * k] = r + k * dR[d]; lines3[nLines3][2 * k + 1] = c + k * dC[d]; }
        nLines3++;
    }
}
vector<int> moves3(Board& b) {
    int order[4] = {1, 2, 0, 3};            // centre columns first
    vector<int> m;
    for (int i = 0; i < 4; i++) if (b.c[3][order[i]] == ' ') m.push_back(order[i]);
    return m;
}
Board drop3(Board b, int col, char p) {
    for (int r = 0; r < 4; r++) if (b.c[r][col] == ' ') { b.c[r][col] = p; break; }
    return b;
}
char winner3(Board& b) {
    for (int i = 0; i < nLines3; i++) {
        char a = b.c[lines3[i][0]][lines3[i][1]], bb = b.c[lines3[i][2]][lines3[i][3]], cc = b.c[lines3[i][4]][lines3[i][5]];
        if (a != ' ' && a == bb && bb == cc) return a;
    }
    return 0;
}
int eval3(Board& b) {
    int s = 0, val[4] = {0, 1, 10, 0};
    for (int i = 0; i < nLines3; i++) {
        int x = 0, o = 0;
        for (int k = 0; k < 3; k++) { char ch = b.c[lines3[i][2 * k]][lines3[i][2 * k + 1]]; if (ch == 'X') x++; if (ch == 'O') o++; }
        if (o == 0) s += val[x];
        if (x == 0) s -= val[o];
    }
    return s;
}
int minimax3(Board b, int depth, int alpha, int beta, bool maxing) {
    nodes3++;
    char w = winner3(b);
    if (w == 'X') return 1000 + depth;
    if (w == 'O') return -1000 - depth;
    vector<int> m = moves3(b);
    if (m.empty()) return 0;
    if (depth == 0) return eval3(b);
    if (maxing) {
        int val = -1000000;
        for (size_t i = 0; i < m.size(); i++) {
            val = max(val, minimax3(drop3(b, m[i], 'X'), depth - 1, alpha, beta, false));
            alpha = max(alpha, val);
            if (alpha >= beta) break;
        }
        return val;
    }
    int val = 1000000;
    for (size_t i = 0; i < m.size(); i++) {
        val = min(val, minimax3(drop3(b, m[i], 'O'), depth - 1, alpha, beta, true));
        beta = min(beta, val);
        if (alpha >= beta) break;
    }
    return val;
}
void bestMove3(Board& b, char p, int depth, int& bestCol, int& bestVal) {
    vector<int> m = moves3(b);
    bestCol = -1; bestVal = 0;
    for (size_t i = 0; i < m.size(); i++) {
        int v = minimax3(drop3(b, m[i], p), depth - 1, -1000000, 1000000, p == 'O');
        if (bestCol == -1 || (p == 'X' && v > bestVal) || (p == 'O' && v < bestVal)) { bestCol = m[i]; bestVal = v; }
    }
}
void print3(Board& b) {
    for (int r = 3; r >= 0; r--) {
        cout << "   |";
        for (int c = 0; c < 4; c++) cout << " " << b.c[r][c] << " |";
        cout << "\n";
    }
    cout << "     0   1   2   3\n";
}
void problem2() {
    banner(2, "Connect-3 (4x4) game - Minimax with Alpha-Beta pruning");
    buildLines3();
    Board b;
    for (int r = 0; r < 4; r++) for (int c = 0; c < 4; c++) b.c[r][c] = ' ';
    char turn = 'X';
    bool human = false;
    if (interactive) {
        cout << "Play as O against the AI (X moves first)? 1 = yes, 0 = watch AI vs AI : ";
        int a; cin >> a; human = (a == 1);
    }
    while (true) {
        vector<int> m = moves3(b);
        int col, val;
        if (turn == 'O' && human) {
            col = -1;
            while (true) {
                cout << "Your column (0-3): "; cin >> col;
                if (col >= 0 && col < 4 && b.c[3][col] == ' ') break;
            }
        } else {
            nodes3 = 0;
            bestMove3(b, turn, turn == 'X' ? 7 : 3, col, val);
            cout << turn << " plays column " << col << "   (minimax value " << val << ", " << nodes3 << " nodes searched)\n";
        }
        b = drop3(b, col, turn);
        print3(b);
        char w = winner3(b);
        if (w) { cout << "*** " << w << " wins ***\n"; break; }
        if (moves3(b).empty()) { cout << "*** Draw ***\n"; break; }
        turn = (turn == 'X') ? 'O' : 'X';
    }
}
// ===================================================================
//                              DRIVER
// ===================================================================
int main() {
    srand((unsigned)time(0));
    cout << fixed << setprecision(2);
    interactive = false;
    problem2();
    return 0;
}
