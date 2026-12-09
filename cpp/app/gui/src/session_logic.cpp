#include "eyelive/gui/session_logic.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <sstream>

namespace eyelive { namespace gui {

// ---- notes
std::string clean_note_text(const std::string& text) {
    std::string s = text; for (char& c : s) if (c == '\t' || c == '\n' || c == '\r') c = ' ';
    const size_t a = s.find_first_not_of(' '); if (a == std::string::npos) return ""; const size_t b = s.find_last_not_of(' '); return s.substr(a, b - a + 1);
}
std::string wall_clock_now() {
    const std::time_t t = std::time(nullptr); std::tm tmv{};
#ifdef _WIN32
    localtime_s(&tmv, &t);
#else
    localtime_r(&t, &tmv);
#endif
    char b[32]; std::strftime(b, sizeof b, "%Y-%m-%d %H:%M:%S", &tmv); return b;
}
bool SessionNotes::open(const std::string& session_path, std::string* error) {
    close(); notes_.clear(); markers_ = 0; path_ = file_for(session_path);
    std::ifstream probe(path_); const bool exists = probe.good() && probe.peek() != std::ifstream::traits_type::eof(); probe.close();
    f_.open(path_, std::ios::app); if (!f_) { if (error) *error = "cannot write the notes file " + path_; path_.clear(); return false; }
    if (!exists) { f_ << "sample\trec_s\ttracker_t\twall_clock\ttext\n"; f_.flush(); }
    return true;
}
void SessionNotes::close() { if (f_.is_open()) { f_.flush(); f_.close(); } }
bool SessionNotes::add(int64_t sample, double rec_s, double tracker_t, const std::string& text, std::string* error) {
    const std::string t = clean_note_text(text); if (t.empty()) { if (error) *error = "the note is empty"; return false; }
    if (!f_.is_open()) { if (error) *error = "no recording: notes are taken while a session records"; return false; }
    SessionNote n; n.sample = sample; n.rec_s = rec_s; n.tracker_t = tracker_t; n.wall = wall_clock_now(); n.text = t;
    char b[96]; std::snprintf(b, sizeof b, "%lld\t%.3f\t%.6f\t", (long long)sample, rec_s, tracker_t); f_ << b << n.wall << '\t' << n.text << '\n'; f_.flush();
    if (!f_) { if (error) *error = "cannot write the notes file " + path_ + " (disk full?)"; return false; }
    notes_.push_back(n); return true;
}
bool SessionNotes::load(const std::string& file, std::vector<SessionNote>& out, std::string* error) {
    out.clear(); std::ifstream f(file); if (!f) { if (error) *error = "cannot read " + file; return false; } std::string line; bool header = true;
    while (std::getline(f, line)) { if (header) { header = false; continue; } if (line.empty()) continue; std::stringstream ss(line); std::string a, b, c, w, t;
        if (!std::getline(ss, a, '\t') || !std::getline(ss, b, '\t') || !std::getline(ss, c, '\t') || !std::getline(ss, w, '\t')) continue; std::getline(ss, t);
        SessionNote n; n.sample = std::atoll(a.c_str()); n.rec_s = std::atof(b.c_str()); n.tracker_t = std::atof(c.c_str()); n.wall = w; n.text = t; out.push_back(n); }
    return true;
}

// ---- signal quality
const char* level_word(Level l) { switch (l) { case Level::Ok: return "OK"; case Level::Check: return "CHECK"; case Level::Problem: return "PROBLEM"; default: return ""; } }
Level rate_level(double measured, double standard) {
    if (!(measured > 0)) return Level::None; if (!(standard > 0)) return Level::Ok; return std::fabs(measured - standard) / standard > 0.02 ? Level::Check : Level::Ok;
}
SignalQuality assess_signal(const ITraceView& tr, const std::vector<Event>& events, double rate, double window_s, double sacc_window_s) {
    SignalQuality q; const int64_t n = tr.size(); if (n <= 0 || !(rate > 0)) { q.tracking_text = "no data yet"; q.saccade_text = "no data yet"; return q; }
    q.has_data = true; const int64_t w = std::min<int64_t>(n, std::max<int64_t>(1, int64_t(window_s * rate))); q.window_s = double(w) / rate;
    int64_t valid = 0; for (int64_t i = n - w; i < n; ++i) valid += tr.valid(i) ? 1 : 0; q.valid_fraction = double(valid) / double(w);
    int64_t run = 0; for (int64_t i = n - 1; i >= 0 && !tr.valid(i) && run < int64_t(600 * rate); --i) ++run;      // current run of invalid samples (capped at 10 min)
    q.lost_for_s = double(run) / rate; q.eye_lost_now = q.lost_for_s >= 0.3;
    char b[128];
    if (q.eye_lost_now) { q.tracking = Level::Problem; std::snprintf(b, sizeof b, "eye lost for %.1f s", q.lost_for_s); }
    else { q.tracking = q.valid_fraction >= 0.9 ? Level::Ok : (q.valid_fraction >= 0.7 ? Level::Check : Level::Problem); std::snprintf(b, sizeof b, "%.0f %% valid", 100.0 * q.valid_fraction); }
    q.tracking_text = b;
    // saccades: final class-1 events whose onset is in the last sacc_window_s
    const int64_t s0 = std::max<int64_t>(0, n - int64_t(sacc_window_s * rate)); const double span_min = double(n - s0) / rate / 60.0; int count = 0; int64_t last_on = -1;
    for (const auto& e : events) { if (e.provisional || e.cls != 1) continue; if (e.onset >= s0 && e.onset < n) ++count; last_on = std::max(last_on, e.onset); }
    q.saccades_per_min = span_min > 0 ? double(count) / span_min : 0; q.since_last_saccade_s = last_on >= 0 ? double(n - 1 - last_on) / rate : -1;
    const double recorded_s = double(n) / rate;
    if (q.eye_lost_now) { q.saccades = Level::None; q.saccade_text = "-"; }
    else if ((q.since_last_saccade_s < 0 && recorded_s > 30) || q.since_last_saccade_s > 30) { q.saccades = Level::Check; std::snprintf(b, sizeof b, "none for %.0f s: units? detector?", q.since_last_saccade_s < 0 ? recorded_s : q.since_last_saccade_s); q.saccade_text = b; }
    else { q.saccades = Level::Ok; std::snprintf(b, sizeof b, "%.0f / min", q.saccades_per_min); q.saccade_text = b; }
    return q;
}

// ---- participant and run
std::string safe_file_part(const std::string& s) {
    std::string o; for (char c : s) { if (o.size() >= 40) break; if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '-' || c == '_') o += c; else if (c == ' ' && !o.empty() && o.back() != '_') o += '_'; }
    while (!o.empty() && o.back() == '_') o.pop_back(); return o;
}
std::string session_stem(const std::string& profile_stem, const std::string& participant, int run, const std::string& date_time) {
    std::string s = profile_stem; const std::string p = safe_file_part(participant); if (!p.empty()) s += "_" + p;
    if (run > 0) { char b[16]; std::snprintf(b, sizeof b, "_run%02d", std::min(run, 999)); s += b; } return s + "_" + date_time;
}

}}  // namespace eyelive::gui
