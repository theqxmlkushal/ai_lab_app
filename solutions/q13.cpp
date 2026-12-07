/*
 * AI Lab - Practice Problem 13: Tic-Tac-Toe - Minimax
 * ------------------------------------------------------------
 * Standalone solution extracted from q_ans.cpp.
 *
 * Compile : g++ -O2 -std=c++11 q13.cpp -o q13
 * Run     : ./q13          (Windows: q13.exe)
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

int TL[8][3] = {{0,1,2},{3,4,5},{6,7,8},{0,3,6},{1,4,7},{2,5,8},{0,4,8},{2,4,6}};
char tttWinner(string& b) {
    for (int i = 0; i < 8; i++)
        if (b[TL[i][0]] != ' ' && b[TL[i][0]] == b[TL[i][1]] && b[TL[i][1]] == b[TL[i][2]]) return b[TL[i][0]];
    return 0;
}
int tttMinimax(string b, char turn, char ai) {
    char w = tttWinner(b);
    int empties = 0;
    for (int i = 0; i < 9; i++) if (b[i] == ' ') empties++;
    if (w) return (w == ai) ? empties + 1 : -(empties + 1);      // faster win = better
    if (empties == 0) return 0;
    char nxt = (turn == 'X') ? 'O' : 'X';
    int best = (turn == ai) ? -1000 : 1000;
    for (int i = 0; i < 9; i++) if (b[i] == ' ') {
        b[i] = turn;
        int v = tttMinimax(b, nxt, ai);
        b[i] = ' ';
        if (turn == ai) best = max(best, v); else best = min(best, v);
    }
    return best;
}
int tttBest(string b, char ai) {
    char human = (ai == 'O') ? 'X' : 'O';
    int bestI = -1, bestV = -1000;
    for (int i = 0; i < 9; i++) if (b[i] == ' ') {
        b[i] = ai;
        int v = tttMinimax(b, human, ai);
        b[i] = ' ';
        if (v > bestV) { bestV = v; bestI = i; }
    }
    return bestI;
}
void tttShow(string& b) {
    for (int r = 0; r < 3; r++) {
        cout << "   " << b[3 * r] << " | " << b[3 * r + 1] << " | " << b[3 * r + 2] << "\n";
        if (r < 2) cout << "  ---+---+---\n";
    }
}
void problem13() {
    banner(13, "Intelligent Tic-Tac-Toe (Human vs Minimax AI)");
    string board(9, ' ');
    char ai = 'O', human = 'X', turn = 'X';
    bool play = false;
    if (interactive) { cout << "Play yourself as X? 1 = yes, 0 = random X vs AI : "; int a; cin >> a; play = (a == 1); }
    if (play) cout << "Cells:\n   1 | 2 | 3\n  ---+---+---\n   4 | 5 | 6\n  ---+---+---\n   7 | 8 | 9\n";
    while (true) {
        int mv;
        if (turn == human) {
            if (play) {
                mv = -1;
                while (mv < 0 || mv > 8 || board[mv] != ' ') { cout << "Your move (1-9): "; cin >> mv; mv--; }
            } else {
                do { mv = rand() % 9; } while (board[mv] != ' ');
            }
        } else {
            mv = tttBest(board, ai);
            cout << "AI plays cell " << mv + 1 << "\n";
        }
        board[mv] = turn;
        tttShow(board); cout << "\n";
        char w = tttWinner(board);
        if (w) { cout << w << " wins!\n"; break; }
        if (board.find(' ') == string::npos) { cout << "It's a draw!\n"; break; }
        turn = (turn == human) ? ai : human;
    }
}
// ===================================================================
//                              DRIVER
// ===================================================================
int main() {
    srand((unsigned)time(0));
    cout << fixed << setprecision(2);
    interactive = false;
    problem13();
    return 0;
}
