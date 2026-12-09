// Recording screen logic: the notes file (written at once, read back), the signal quality of the last seconds, participant / run file names.
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include "eyelive/gui/session_logic.hpp"
using namespace eyelive;
using namespace eyelive::gui;
namespace fs = std::filesystem;
static int fails = 0;
#define CHECK(c, ...) do { if (!(c)) { ++fails; std::printf("FAIL %s:%d: ", __FILE__, __LINE__); std::printf(__VA_ARGS__); std::printf("\n"); } } while (0)

static VectorTrace make_trace(double rate, double seconds, double invalid_from_s = -1, double invalid_to_s = -1) {
    SessionInfo info; info.rate_hz = rate; VectorTrace tr(info); const int64_t n = int64_t(rate * seconds);
    for (int64_t i = 0; i < n; ++i) { Sample s; s.t = double(i) / rate; s.x = 0; s.y = 0; const double t = double(i) / rate; s.flags = (t >= invalid_from_s && t < invalid_to_s) ? kFlagBlink : kFlagValid; tr.push(s); }
    return tr;
}
static Event sacc(int64_t on, int64_t off, bool provisional = false) { Event e; e.onset = on; e.offset = off; e.cls = 1; e.provisional = provisional; return e; }

int main() {
    const std::string dir = (fs::temp_directory_path() / "eyelive_session_logic_test").string(); fs::remove_all(dir); fs::create_directories(dir);
    // ---- notes
    CHECK(clean_note_text("  a\tb\nc  ") == "a b c", "clean: '%s'", clean_note_text("  a\tb\nc  ").c_str()); CHECK(clean_note_text(" \t ").empty(), "blank note");
    {
        SessionNotes n; std::string err; CHECK(!n.add(1, 0.001, 0, "too early", &err) && err.find("no recording") != std::string::npos, "a note without a session is refused: %s", err.c_str());
        const std::string sess = dir + "/P01_run01.eyelive"; CHECK(n.open(sess, &err) && n.is_open() && n.path() == sess + ".notes.tsv", "open: %s", err.c_str());
        CHECK(n.add(1500, 1.5, 1234.5, "participant\tsneezed\n", &err), "add: %s", err.c_str()); CHECK(!n.add(1600, 1.6, 0, "   ", &err) && n.notes().size() == 1, "empty note refused");
        CHECK(n.next_marker_number() == 1, "first marker"); CHECK(n.add(2000, 2.0, 1235.0, "marker 1", &err), "marker"); n.count_marker(); CHECK(n.next_marker_number() == 2, "second marker number");
        // written at once: readable while the file is still open
        std::vector<SessionNote> back; CHECK(SessionNotes::load(n.path(), back, &err) && back.size() == 2, "read back while open: %zu", back.size());
        if (back.size() == 2) { CHECK(back[0].sample == 1500 && std::abs(back[0].rec_s - 1.5) < 1e-9 && std::abs(back[0].tracker_t - 1234.5) < 1e-6 && back[0].text == "participant sneezed" && back[0].wall.size() == 19, "first note fields: '%s' '%s'", back[0].text.c_str(), back[0].wall.c_str()); CHECK(back[1].text == "marker 1", "second note"); }
        n.close(); CHECK(!n.is_open(), "closed");
        SessionNotes m; CHECK(m.open(sess, &err) && m.notes().empty() && m.add(3000, 3.0, 0, "after reopen", &err), "reopen appends"); m.close(); CHECK(SessionNotes::load(sess + ".notes.tsv", back, &err) && back.size() == 3, "one header only, 3 notes: %zu", back.size());
        SessionNotes bad; CHECK(!bad.open(dir + "/no_such_dir/x.eyelive", &err) && !bad.is_open(), "unwritable folder refused");
    }
    // ---- signal quality
    {   SessionInfo info; info.rate_hz = 1000; VectorTrace empty(info); const SignalQuality q = assess_signal(empty, {}, 1000); CHECK(!q.has_data && q.tracking == Level::None && q.tracking_text == "no data yet", "empty trace"); }
    {   const VectorTrace tr = make_trace(1000, 20); std::vector<Event> ev; for (int k = 0; k < 10; ++k) ev.push_back(sacc(k * 2000 + 100, k * 2000 + 140)); ev.push_back(sacc(19500, 19520, true));
        const SignalQuality q = assess_signal(tr, ev, 1000); CHECK(q.has_data && q.valid_fraction == 1.0 && q.tracking == Level::Ok && !q.eye_lost_now, "clean signal: %s", q.tracking_text.c_str());
        CHECK(std::abs(q.saccades_per_min - 30.0) < 0.01 && q.saccades == Level::Ok && q.saccade_text == "30 / min", "10 saccades in 20 s = 30 / min (provisional ignored): %.2f '%s'", q.saccades_per_min, q.saccade_text.c_str()); }
    {   const VectorTrace tr = make_trace(1000, 20, 12.0, 14.5); const SignalQuality q = assess_signal(tr, {sacc(15000, 15030)}, 1000); CHECK(std::abs(q.valid_fraction - 0.75) < 1e-9 && q.tracking == Level::Check && !q.eye_lost_now, "2.5 s lost in the last 10 s: %.3f %s", q.valid_fraction, q.tracking_text.c_str()); }
    {   const VectorTrace tr = make_trace(500, 20, 19.0, 100); const SignalQuality q = assess_signal(tr, {sacc(9000, 9020)}, 500); CHECK(q.eye_lost_now && q.tracking == Level::Problem && std::abs(q.lost_for_s - 1.0) < 0.01 && q.tracking_text == "eye lost for 1.0 s", "eye lost now: '%s'", q.tracking_text.c_str()); CHECK(q.saccades == Level::None, "no saccade verdict while the eye is lost"); }
    {   const VectorTrace tr = make_trace(1000, 45); const SignalQuality q = assess_signal(tr, {sacc(5000, 5030)}, 1000); CHECK(q.saccades == Level::Check && q.saccade_text.find("none for 40 s") == 0, "no saccade for 40 s: '%s'", q.saccade_text.c_str());
        const SignalQuality r = assess_signal(make_trace(1000, 20), {}, 1000); CHECK(r.saccades == Level::Ok && r.since_last_saccade_s < 0, "no saccade yet after 20 s is not a problem yet"); const SignalQuality s = assess_signal(tr, {}, 1000); CHECK(s.saccades == Level::Check, "none in 45 s is"); }
    CHECK(rate_level(999.7, 1000) == Level::Ok && rate_level(960, 1000) == Level::Check && rate_level(0, 1000) == Level::None && rate_level(500, 0) == Level::Ok, "rate levels");
    CHECK(std::string(level_word(Level::Problem)) == "PROBLEM" && std::string(level_word(Level::None)).empty(), "level words");
    // ---- participant and run
    CHECK(safe_file_part(" P 01/../é x ") == "P_01x" || safe_file_part(" P 01/../é x ") == "P_01_x", "safe part: '%s'", safe_file_part(" P 01/../é x ").c_str());
    CHECK(safe_file_part("../..") .empty() && safe_file_part(std::string(80, 'a')).size() == 40, "no path, at most 40 characters");
    CHECK(session_stem("Lab_A", "P01", 3, "20261209_140000") == "Lab_A_P01_run03_20261209_140000", "stem with participant: %s", session_stem("Lab_A", "P01", 3, "20261209_140000").c_str());
    CHECK(session_stem("Lab_A", "", 0, "20261209_140000") == "Lab_A_20261209_140000" && session_stem("Lab_A", "  ", 2, "d") == "Lab_A_run02_d", "stem without participant");
    fs::remove_all(dir); if (fails == 0) std::printf("session logic: OK\n"); return fails ? 1 : 0;
}
