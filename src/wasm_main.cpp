// nags_wasm: nags_enhanced compiled to WebAssembly for the browser (web/).
//
// The browser build is single-threaded: there is no input thread, so instead
// of uci::run()'s blocking loop, JavaScript calls nags_command() once per UCI
// line from a Web Worker. "go" searches synchronously on the caller and
// prints "bestmove" before returning, so it must carry a finite limit
// (movetime, depth, nodes or a clock); "go infinite" and "go ponder" are
// turned into a short timed search. Output lines go to stdout, which the
// Emscripten runtime hands to Module.print.

#include "ClassicEngine.h"
#include "FastBoard.h"
#include "Uci.h"

#include <atomic>
#include <emscripten/emscripten.h>
#include <memory>
#include <string>
#include <vector>

namespace {

std::unique_ptr<ClassicEngine<FastBoard>> engine;

ClassicEngine<FastBoard> &instance() {
    if (!engine) engine = std::make_unique<ClassicEngine<FastBoard>>("NAGS", /*useHashTable=*/true);
    return *engine;
}

void setOption(const std::vector<std::string> &tokens) {
    std::string name, value;
    size_t i = 1;
    if (i < tokens.size() && tokens[i] == "name") ++i;
    for (; i < tokens.size() && tokens[i] != "value"; ++i) name += (name.empty() ? "" : " ") + tokens[i];
    if (i < tokens.size() && tokens[i] == "value") ++i;
    for (; i < tokens.size(); ++i) value += (value.empty() ? "" : " ") + tokens[i];
    if (name == "Threads") {
        uci::send("info string Threads is fixed at 1 in the browser build");
        return;
    }
    std::string message;
    bool ok = instance().setOption(name, value, message);
    if (!ok && message.empty()) message = "unknown option '" + name + "'";
    if (!message.empty()) uci::send("info string " + message);
}

void setPosition(const std::vector<std::string> &tokens) {
    std::string fen;
    std::vector<std::string> moves;
    size_t i = 1;
    if (i < tokens.size() && tokens[i] == "startpos") {
        ++i;
    } else if (i < tokens.size() && tokens[i] == "fen") {
        for (++i; i < tokens.size() && tokens[i] != "moves"; ++i) fen += (fen.empty() ? "" : " ") + tokens[i];
        if (fen.empty()) {
            uci::send("info string error: expected 'position startpos' or 'position fen <fen>'");
            return;
        }
    } else {
        uci::send("info string error: expected 'position startpos' or 'position fen <fen>'");
        return;
    }
    if (i < tokens.size() && tokens[i] == "moves")
        for (++i; i < tokens.size(); ++i) moves.push_back(tokens[i]);
    std::string error;
    if (!instance().setPosition(fen, moves, error)) uci::send("info string error: " + error);
}

void go(const std::vector<std::string> &tokens) {
    uci::GoParams params;
    std::string error;
    if (!uci::parseGo(tokens, params, error)) {
        uci::send("info string error: " + error);
        return;
    }
    if (params.perft > 0) {
        uci::send("Nodes searched: " + std::to_string(instance().perft(params.perft)));
        return;
    }
    // Nothing can send "stop" while the search runs, so it needs a limit.
    if (params.infinite || params.ponder) {
        params.infinite = params.ponder = false;
        if (params.movetime == 0 && params.depth == 0 && params.nodes == 0) params.movetime = 5000;
    }
    std::atomic<bool> stop{false}, ponder{false};
    instance().go(params, stop, ponder);
}

} // namespace

extern "C" {

// Handles one UCI command line. Returns 0, or 1 for "quit".
EMSCRIPTEN_KEEPALIVE int nags_command(const char *line) {
    auto tokens = uci::tokenize(line ? line : "");
    if (tokens.empty()) return 0;
    const std::string &cmd = tokens[0];
    auto &e = instance();

    if (cmd == "uci") {
        uci::send("id name " + e.name());
        uci::send("id author " + e.author());
        for (const auto &opt : e.optionLines())
            if (opt.find("name Threads ") == std::string::npos && opt.find("name SyzygyPath ") == std::string::npos)
                uci::send(opt);
        uci::send("uciok");
    } else if (cmd == "isready") {
        uci::send("readyok");
    } else if (cmd == "ucinewgame") {
        e.newGame();
    } else if (cmd == "setoption") {
        setOption(tokens);
    } else if (cmd == "position") {
        setPosition(tokens);
    } else if (cmd == "go" || cmd == "perft") {
        if (cmd == "perft") tokens = {"go", "perft", tokens.size() > 1 ? tokens[1] : "1"};
        go(tokens);
    } else if (cmd == "d" || cmd == "fen") {
        uci::send(e.fen());
    } else if (cmd == "eval") {
        uci::send(e.staticEvaluation());
    } else if (cmd == "stop" || cmd == "ponderhit" || cmd == "debug" || cmd == "register") {
        // Searches finish before the next command is read.
    } else if (cmd == "quit") {
        return 1;
    } else {
        uci::send("info string unknown command '" + cmd + "'");
    }
    return 0;
}

} // extern "C"

int main() {
    instance(); // build attack tables and load the embedded network up front
    return 0;
}
