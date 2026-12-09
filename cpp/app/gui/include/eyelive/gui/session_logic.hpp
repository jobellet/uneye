// Logic of the recording screen for the experimenter (no ImGui here: it is tested without a window).
//   * SessionNotes: notes and markers typed during a recording, written at once to "<session>.notes.tsv" (one line per note, flushed: a crash loses nothing).
//   * assess_signal: the quality of the last seconds of the stream (tracking, saccade rate, eye lost now), as words and levels for the tiles of the Live tab.
//   * session file names with a participant and a run number.
#pragma once
#include <cstdint>
#include <fstream>
#include <string>
#include <vector>
#include "eyelive/trace.hpp"
#include "eyelive/types.hpp"

namespace eyelive { namespace gui {

// ---- notes and markers
struct SessionNote {
    int64_t sample = 0;          // index of the newest sample when the note was taken
    double rec_s = 0;            // recording time (sample / rate), the time axis of the plots
    double tracker_t = 0;        // time stamp of that sample from the tracker (seconds, the tracker's clock)
    std::string wall;            // local wall-clock time, "2026-12-09 14:07:31"
    std::string text;
};

class SessionNotes {
 public:
    static std::string file_for(const std::string& session_path) { return session_path + ".notes.tsv"; }
    bool open(const std::string& session_path, std::string* error);           // creates the file with its header (an existing one is appended to)
    void close();
    bool is_open() const { return f_.is_open(); }
    // appends one note and flushes it to the disk; tabs and line breaks of the text become spaces; an empty text is refused
    bool add(int64_t sample, double rec_s, double tracker_t, const std::string& text, std::string* error);
    const std::vector<SessionNote>& notes() const { return notes_; }
    const std::string& path() const { return path_; }
    int next_marker_number() const { return markers_ + 1; }                   // "marker 1", "marker 2", ...: the quick key M
    void count_marker() { ++markers_; }
    static bool load(const std::string& file, std::vector<SessionNote>& out, std::string* error);   // reads a notes file back (tests, review)
 private:
    std::ofstream f_; std::string path_; std::vector<SessionNote> notes_; int markers_ = 0;
};
std::string clean_note_text(const std::string& text);                         // one line, no tabs, trimmed
std::string wall_clock_now();

// ---- signal quality of the last seconds
enum class Level { None, Ok, Check, Problem };
struct SignalQuality {
    bool has_data = false;
    double window_s = 0;                 // length actually used (shorter at the start)
    double valid_fraction = 1;           // samples marked valid in the window
    bool eye_lost_now = false;           // the last 300 ms are all invalid
    double lost_for_s = 0;               // how long the current run of invalid samples lasts
    double saccades_per_min = 0;         // final saccades (class 1) of the last 60 s
    double since_last_saccade_s = -1;    // -1 = none yet
    Level tracking = Level::None, saccades = Level::None;
    std::string tracking_text, saccade_text;   // what the tile says: never the colour alone
};
// tr: the live trace; events sorted by onset; rate in Hz
SignalQuality assess_signal(const ITraceView& tr, const std::vector<Event>& events, double rate_hz, double window_s = 10.0, double saccade_window_s = 60.0);
// measured rate against the standard one (a 2 % difference or more is worth a look)
Level rate_level(double measured_hz, double standard_hz);
const char* level_word(Level l);         // "", "OK", "CHECK", "PROBLEM"

// ---- participant and run
std::string safe_file_part(const std::string& s);       // letters, digits, '-' and '_' only (spaces become '_'), at most 40 characters
// "<profile>_<participant>_run<NN>_<date>_<time>" without the extension; participant may be empty (then no participant part)
std::string session_stem(const std::string& profile_stem, const std::string& participant, int run, const std::string& date_time);

}}  // namespace eyelive::gui
