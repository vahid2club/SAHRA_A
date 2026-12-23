#include <juce_audio_utils/juce_audio_utils.h>
#include "BinaryData.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <vector>
using namespace juce;

static const StringArray speeds { "1/4","1/8","1/8T","1/16","1/16T","1/32" };
static const double speedLen[] = { 1.0, 0.5, 1.0/3.0, 0.25, 1.0/6.0, 0.125 };
static const StringArray meters { "4/4","3/4","6/8","7/8","5/8" };
static const int meterNum[] = { 4,3,6,7,5 }, meterDen[] = { 4,4,8,8,8 };
static const StringArray modes { "Seq","Poly","Up","Down","Up/Down","Random","Chord Seq" };
static const StringArray starts { "Next Beat","Next 1/4","Next 1/2","Next Bar" }, sections { "ARP","GUITAR" };
constexpr int ROWS = 24, STEPS = 32;

class Arp : public AudioProcessor
{
public:
    AudioProcessorValueTreeState params;
    std::atomic<int> mask[STEPS], vel[STEPS], tie[STEPS], gtr[STEPS];
    std::atomic<int> playStep { -1 };

    Arp() : AudioProcessor(BusesProperties().withOutput("Out", AudioChannelSet::stereo(), true)),
            params(*this, nullptr, "P", layout())
    {
        for (int i = 0; i < STEPS; ++i) { const int r[] = {0,4,7}; mask[i] = 1 << r[i % 3]; vel[i] = 100; tie[i] = 0;
            gtr[i] = i % 8 == 0 || i % 8 == 2 || i % 8 == 6 ? 128 : i % 8 == 3 || i % 8 == 5 ? 64 : 0; }
        chord.reserve(256); pending.reserve(256); voices.reserve(512);
    }

    static AudioProcessorValueTreeState::ParameterLayout layout()
    {
        AudioProcessorValueTreeState::ParameterLayout l;
        auto choice = [&](const char* id, const StringArray& s, int d)
            { l.add(std::make_unique<AudioParameterChoice>(ParameterID{id,1}, id, s, d)); };
        auto num = [&](const char* id, int lo, int hi, int d)
            { l.add(std::make_unique<AudioParameterInt>(ParameterID{id,1}, id, lo, hi, d)); };
        choice("speed", speeds, 1); choice("meter", meters, 0); choice("mode", modes, 0);
        num("length", 1, STEPS, 8); num("octaves", 1, 4, 1); num("gate", 5, 100, 80);
        num("strum", 0, 100, 0); num("strumms", 0, 80, 25); num("human", 0, 30, 5);
        choice("start", starts, 0); choice("section", sections, 0); num("shuffle", 0, 100, 0);
        l.add(std::make_unique<AudioParameterBool>(ParameterID{"hold",1}, "hold", false));
        return l;
    }
    int get(const char* id) const { return (int) params.getRawParameterValue(id)->load(); }

    void prepareToPlay(double sr, int) override { sampleRate = sr; reset(); }
    void releaseResources() override { reset(); }
    void reset() override
    {
        chord.clear(); pending.clear(); voices.clear();
        std::fill(std::begin(down), std::end(down), false);
        freeP = origin = lastP = 0; lastStep = -1; counter = 0; playStep = -1;
    }

    void processBlock(AudioBuffer<float>& audio, MidiBuffer& midi) override
    {
        audio.clear();
        MidiBuffer out;
        double bpm = 120.0, hostP = 0.0; bool playing = false;
        if (auto* ph = getPlayHead())
            if (auto pos = ph->getPosition())
            {
                bpm = pos->getBpm().orFallback(120.0);
                hostP = pos->getPpqPosition().orFallback(0.0);
                playing = pos->getIsPlaying();
            }

        const int meter = get("meter");
        const double len = speedLen[get("speed")];
        const double beat = 4.0 / meterDen[meter];
        const double bar = beat * meterNum[meter];
        const double shuffle = get("shuffle") / 100.0 * len * 0.5;
        const bool hold = get("hold") != 0;
        ppqPerMs = bpm / 60000.0;
        const double inc = bpm / (60.0 * sampleRate);

        if (playing != wasPlaying)
        {
            flush(out, 0); wasPlaying = playing; lastStep = -1; freeP = 0;
            origin = playing ? std::floor(hostP / bar) * bar : 0.0;
            lastP = playing ? hostP : 0.0;
            if (!pending.empty()) { chord = pending; pending.clear(); }
            if (!playing)   // transport stopped: drop notes that are only latched
                chord.erase(std::remove_if(chord.begin(), chord.end(), [this](const Note& n) { return !down[n.number]; }), chord.end());
        }
        if (wasHold && !hold)   // hold switched off: keep only physically held keys
        {
            auto released = [this](const Note& n) { return !down[n.number]; };
            chord.erase(std::remove_if(chord.begin(), chord.end(), released), chord.end());
            pending.erase(std::remove_if(pending.begin(), pending.end(), released), pending.end());
        }
        wasHold = hold;

        auto it = midi.begin();
        for (int i = 0; i < audio.getNumSamples(); ++i)
        {
            const double p = playing ? hostP + i * inc : freeP;
            if (!playing) freeP += inc;
            if (p < lastP - 0.001) { flush(out, i); origin = std::floor(p / bar) * bar; lastStep = -1; }  // loop/jump
            lastP = p;

            for (; it != midi.end() && (*it).samplePosition <= i; ++it)
            {
                const auto m = (*it).getMessage();
                if (m.isNoteOn())
                {
                    const bool fresh = std::none_of(std::begin(down), std::end(down), [](bool b) { return b; });
                    const Note n { m.getNoteNumber(), m.getChannel(), m.getVelocity() };
                    down[n.number] = true;
                    if (fresh)   // new chord: start on the next beat
                    {
                        pending.clear();
                        startAt = p;
                        const int q = get("start");
                        const double unit = q == 0 ? beat : q == 1 ? 1.0 : q == 2 ? 2.0 : bar;
                        if (playing || !chord.empty())
                        {
                            const double base = playing ? std::floor(p / bar) * bar : origin + std::floor((p - origin) / bar) * bar;
                            const double prev = base + std::floor((p - base) / unit) * unit;
                            startAt = (p - prev < beat * 0.15) ? prev : jmin(prev + unit, base + bar);
                        }
                        add(pending, n);
                    }
                    else add(pending.empty() ? chord : pending, n);
                }
                else if (m.isNoteOff())
                {
                    down[m.getNoteNumber()] = false;
                    if (!hold)
                    {
                        remove(chord, m.getNoteNumber()); remove(pending, m.getNoteNumber());
                        if (chord.empty()) flush(out, i);
                    }
                }
                else
                {
                    if (m.isAllNotesOff() || m.isAllSoundOff())
                    { flush(out, i); chord.clear(); pending.clear(); std::fill(std::begin(down), std::end(down), false); }
                    out.addEvent(m, i);
                }
            }

            if (!pending.empty() && p >= startAt)
            {
                flush(out, i); chord = pending; pending.clear();
                origin = startAt; lastStep = -1; counter = 0;
            }

            sendDue(out, i, p);

            if (chord.empty()) { playStep = -1; continue; }
            const double rel = p - origin;
            auto step = (long long) std::floor(rel / len);
            auto startOf = [&](long long k) { return k * len + ((k & 1) ? shuffle : 0.0); };
            if (rel < startOf(step)) --step;
            if (step >= 0 && step != lastStep)
            {
                lastStep = step;
                trigger((int) (step % get("length")), origin + startOf(step), startOf(step + 1) - startOf(step), len);
                sendDue(out, i, p);
            }
        }
        midi.swapWith(out);
    }

    AudioProcessorEditor* createEditor() override;
    bool hasEditor() const override { return true; }
    const String getName() const override { return "SAHRA ARP"; }
    bool acceptsMidi() const override { return true; }
    bool producesMidi() const override { return true; }
    double getTailLengthSeconds() const override { return 0; }
    int getNumPrograms() override { return 1; }
    int getCurrentProgram() override { return 0; }
    void setCurrentProgram(int) override {}
    const String getProgramName(int) override { return {}; }
    void changeProgramName(int, const String&) override {}

    void getStateInformation(MemoryBlock& d) override
    {
        auto state = params.copyState();
        for (int i = 0; i < STEPS; ++i)
        {
            state.setProperty("m" + String(i), mask[i].load(), nullptr);
            state.setProperty("v" + String(i), vel[i].load(), nullptr);
            state.setProperty("t" + String(i), tie[i].load(), nullptr);
            state.setProperty("g" + String(i), gtr[i].load(), nullptr);
        }
        if (auto x = state.createXml()) copyXmlToBinary(*x, d);
    }
    void setStateInformation(const void* data, int size) override
    {
        if (auto x = getXmlFromBinary(data, size))
        {
            auto state = ValueTree::fromXml(*x);
            for (int i = 0; i < STEPS; ++i)
            {
                mask[i] = (int) state.getProperty("m" + String(i), 0);
                vel[i] = (int) state.getProperty("v" + String(i), 100);
                tie[i] = (int) state.getProperty("t" + String(i), 0);
                gtr[i] = (int) state.getProperty("g" + String(i), 0);
            }
            params.replaceState(state);
        }
    }

private:
    struct Note { int number, channel, velocity; };
    struct Voice { int note, channel, velocity; double onAt, offAt; bool on; };
    std::vector<Note> chord, pending;
    std::vector<Voice> voices;
    bool down[128] {};
    Random random;
    double sampleRate = 44100, freeP = 0, origin = 0, lastP = 0, startAt = 0;
    long long lastStep = -1;
    int counter = 0;
    bool wasPlaying = false, wasHold = false;

    static void remove(std::vector<Note>& v, int n)
    { v.erase(std::remove_if(v.begin(), v.end(), [n](const Note& x) { return x.number == n; }), v.end()); }
    static void add(std::vector<Note>& v, const Note& n)
    {
        remove(v, n.number); v.push_back(n);
        std::sort(v.begin(), v.end(), [](const Note& a, const Note& b) { return a.number < b.number; });
    }
    void flush(MidiBuffer& out, int i)
    {
        for (auto& v : voices) if (v.on) out.addEvent(MidiMessage::noteOff(v.channel, v.note), i);
        voices.clear();
    }
    void sendDue(MidiBuffer& out, int i, double p)
    {
        for (size_t k = 0; k < voices.size();)
        {
            auto& v = voices[k];
            if (v.on && p >= v.offAt)
            { out.addEvent(MidiMessage::noteOff(v.channel, v.note), i); voices.erase(voices.begin() + (long) k); continue; }
            if (!v.on && p >= v.onAt)
            { out.addEvent(MidiMessage::noteOn(v.channel, v.note, (uint8) v.velocity), i); v.on = true; }
            ++k;
        }
    }
    double ppqPerMs = 0.002;
    void emit(int note, int channel, int velocity, double on, double off)
    {
        if (note < 0 || note > 127) return;
        const double h = get("human") * ppqPerMs * random.nextDouble();
        voices.push_back({ note, channel, jlimit(1, 127, velocity + random.nextInt(get("human") + 1) - get("human") / 2),
                           on + h, jmax(off, on + h + 0.02), false });
    }
    void trigger(int s, double time, double stepLen, double len)
    {
        playStep = s;
        const int n = (int) chord.size(), mode = get("mode"), ch = chord[0].channel;
        const int v = vel[s].load() * chord[0].velocity / 100;
        const double off = time + stepLen * get("gate") / 100.0;
        if (get("section") == 1)
        {
            const int bits = gtr[s].load();
            if (bits == 0) return;
            int str[6], note = 40;   // 6th string upwards from E2
            while (note % 12 != chord[0].number % 12) ++note;
            for (int k = 0; k < 6; ++k)
            {
                str[k] = note;
                bool found = false;
                while (!found) { ++note; for (auto& c : chord) found = found || c.number % 12 == note % 12; }
            }
            const double gap = get("strumms") * ppqPerMs / 5.0;
            const double end = (bits & 256) ? time + 0.06 : off;
            for (int k = 0; k < 6; ++k)
            {
                if (bits & (128 | 256)) emit(str[k], ch, v, time + gap * k, end);
                if ((bits & 64) && k >= 2) emit(str[k], ch, v * 85 / 100, time + gap * (5 - k), off);
                if (bits & (1 << k)) emit(str[k], ch, v, time, off);
            }
            return;
        }
        const int rows = mask[s].load(), total = n * get("octaves");
        if (rows == 0) return;
        const double strum = get("strum") / 100.0 * len * 0.15;
        int played = 0;
        auto at = [&] { return time + strum * played++; };
        auto push = [&](int index)
        { const Note& h = chord[(size_t) (index % n)]; emit(h.number + 12 * (index / n), h.channel, v, at(), off); };
        if (mode == 0)
            for (int r = 0; r < ROWS; ++r)
            {
                const int bit = 1 << r;
                if (!(rows & bit) || (s > 0 && (tie[s].load() & bit))) continue;
                int k = 0;   // long note: count tied cells
                while (s + k + 1 < get("length") && (tie[s + k + 1].load() & mask[s + k + 1].load() & bit)) ++k;
                emit(chord[0].number + r, ch, v, at(), off + k * len);
            }
        else if (mode == 6) { for (int r = 0; r < 8; ++r) if (rows & (1 << r)) push(r); }
        else if (mode == 1) { for (int k = 0; k < total; ++k) push(k); }
        else
        {
            int idx = counter % total;
            if (mode == 3) idx = total - 1 - idx;
            if (mode == 4 && total > 1) { idx = counter % (2 * total - 2); if (idx >= total) idx = 2 * total - 2 - idx; }
            if (mode == 5) idx = random.nextInt(total);
            ++counter;
            push(idx);
        }
    }
};

const Colour bg(0xff141414), panel(0xff2b2b2b), line(0xff0b0b0b), accent(0xfffcc019), noteCol(0xfffcc019), text(0xffd6d6d6);

struct Metal : LookAndFeel_V4
{
    void drawRotarySlider(Graphics& g, int x, int y, int w, int h, float pos, float a0, float a1, Slider&) override
    {
        const float r = jmin(w, h) * 0.5f - 3, cx = x + w * 0.5f, cy = y + h * 0.5f, a = a0 + pos * (a1 - a0);
        Path track, arc;
        track.addCentredArc(cx, cy, r, r, 0, a0, a1, true);
        arc.addCentredArc(cx, cy, r, r, 0, a0, a, true);
        g.setColour(line); g.strokePath(track, PathStrokeType(3.0f));
        g.setColour(accent.withAlpha(0.25f)); g.strokePath(arc, PathStrokeType(7.0f));
        g.setColour(accent); g.strokePath(arc, PathStrokeType(2.5f));
        const float k = r - 5;
        g.setGradientFill(ColourGradient(Colour(0xff555555), cx, cy - k, Colour(0xff1c1c1c), cx, cy + k, false));
        g.fillEllipse(cx - k, cy - k, 2 * k, 2 * k);
        g.setColour(text);
        g.drawLine(cx + std::sin(a) * k * 0.5f, cy - std::cos(a) * k * 0.5f, cx + std::sin(a) * k * 0.9f, cy - std::cos(a) * k * 0.9f, 2.0f);
    }
};

struct Roll : Component, Timer
{
    Arp& a; bool paintOn = true; int startStep = 0, startRow = 0;
    bool guitar() const { return a.get("section") == 1; }
    int rows() const { return guitar() ? 9 : a.get("mode") == 6 ? 8 : ROWS; }
    std::atomic<int>* cells() const { return guitar() ? a.gtr : a.mask; }
    String name(int r) const
    {
        if (guitar()) return StringArray{"6","5","4","3","2","1","Up","Down","Mute"}[r];
        if (a.get("mode") == 6) return String(r + 1);
        return String(StringArray{"C","C#","D","D#","E","F","F#","G","G#","A","A#","B"}[r % 12]) + String(3 + r / 12);
    }
    static constexpr int LEFT = 44, TOP = 22, VEL = 80;
    Roll(Arp& p) : a(p) { startTimerHz(30); }
    void timerCallback() override { repaint(); }
    float cw() const { return (getWidth() - LEFT) / (float) a.get("length"); }
    float ch() const { return (getHeight() - TOP - VEL) / (float) rows(); }

    void paint(Graphics& g) override
    {
        g.fillAll(bg);
        const int length = a.get("length"), m = a.get("meter"), now = a.playStep.load();
        const double len = speedLen[a.get("speed")], beat = 4.0 / meterDen[m], bar = beat * meterNum[m];
        auto onLine = [](double t, double unit) { return std::abs(t / unit - std::round(t / unit)) < 0.001; };
        for (int r = 0; r < rows(); ++r)
        {
            const float y = TOP + (rows() - 1 - r) * ch();
            const bool black = !guitar() && a.get("mode") != 6 && String("010100101010")[r % 12] == '1';
            g.setColour(black ? panel.darker(0.5f) : panel);
            g.fillRect((float) LEFT, y, (float) (getWidth() - LEFT), ch() - 1);
            g.setColour(text); g.setFont(11.0f);
            g.drawText(name(r), 0, (int) y, LEFT - 6, (int) ch(), Justification::centredRight);
        }
        for (int s = 0; s < length; ++s)
        {
            const float x = LEFT + s * cw();
            const bool isBar = onLine(s * len, bar), isBeat = onLine(s * len, beat);
            if (s == now) { g.setColour(accent.withAlpha(0.18f)); g.fillRect(x, (float) TOP, cw(), (float) (getHeight() - TOP)); }
            g.setColour(isBar ? accent : isBeat ? Colour(0xff6a7078) : line);
            g.fillRect(x, (float) TOP, isBar ? 2.0f : 1.0f, (float) (getHeight() - TOP));
            if (isBeat) { g.setColour(text); g.drawText(String((int) std::round(std::fmod(s * len, bar) / beat) + 1), (int) x + 4, 0, 30, TOP, Justification::centredLeft); }
            for (int r = 0; r < rows(); ++r)
                if (cells()[s].load() & (1 << r))
                {
                    const bool tied = !guitar() && s > 0 && (a.tie[s].load() & (1 << r));
                    g.setColour(noteCol.withAlpha(0.45f + 0.55f * a.vel[s].load() / 127.0f));
                    g.fillRoundedRectangle(x + (tied ? -3 : 2), TOP + (rows() - 1 - r) * ch() + 1, cw() - (tied ? -1 : 4), ch() - 3, 2.0f);
                }
            const float h = (VEL - 8) * a.vel[s].load() / 127.0f;
            g.setColour(accent);
            g.fillRect(x + 3, getHeight() - h, jmin(6.0f, cw() - 4), h);
        }
    }
    int stepAt(const MouseEvent& e) const { return jlimit(0, a.get("length") - 1, (int) ((e.x - LEFT) / cw())); }
    int rowAt(const MouseEvent& e) const { return jlimit(0, rows() - 1, rows() - 1 - (int) ((e.y - TOP) / ch())); }
    bool inVel(const MouseEvent& e) const { return e.getMouseDownY() >= getHeight() - VEL; }
    void edit(const MouseEvent& e)
    {
        if (e.x < LEFT) return;
        const int s = stepAt(e);
        if (inVel(e)) a.vel[s] = jlimit(1, 127, (getHeight() - e.y) * 127 / (VEL - 8));
        else if (e.y >= TOP && e.y < getHeight() - VEL)
        {
            const int bit = 1 << startRow;
            for (int k = jmin(s, startStep); k <= jmax(s, startStep); ++k)   // drag sideways = long note
            {
                cells()[k] = paintOn ? (cells()[k].load() | bit) : (cells()[k].load() & ~bit);
                if (!guitar()) a.tie[k] = paintOn && k > startStep ? (a.tie[k].load() | bit) : (a.tie[k].load() & ~bit);
            }
        }
        repaint();
    }
    void mouseDown(const MouseEvent& e) override
    {
        if (e.x >= LEFT && e.y >= TOP && !inVel(e))
        {
            startStep = stepAt(e); startRow = rowAt(e);
            paintOn = !(cells()[startStep].load() & (1 << startRow));
        }
        edit(e);
    }
    void mouseDrag(const MouseEvent& e) override { edit(e); }
};

struct Editor : AudioProcessorEditor
{
    using State = AudioProcessorValueTreeState;
    Arp& a; Roll roll; Metal look; Image logo;
    ComboBox combo[5]; std::unique_ptr<State::ComboBoxAttachment> comboAt[5];
    Slider knob[7]; std::unique_ptr<State::SliderAttachment> knobAt[7];
    Label labels[12];
    TextButton hold { "HOLD" }, clear { "Clear" }, imp { "Load Preset" }, exp { "Save Preset" }, oneBar { "1 Bar" };
    std::unique_ptr<State::ButtonAttachment> holdAt;
    std::unique_ptr<FileChooser> chooser;

    Editor(Arp& p) : AudioProcessorEditor(p), a(p), roll(p)
    {
        look.setColour(ComboBox::backgroundColourId, bg);
        look.setColour(PopupMenu::backgroundColourId, panel);
        look.setColour(Slider::rotarySliderFillColourId, accent);
        look.setColour(Slider::thumbColourId, text);
        look.setColour(TextButton::buttonColourId, bg);
        look.setColour(TextButton::buttonOnColourId, accent.darker(0.3f));
        setLookAndFeel(&look);

        const char* cid[] = { "speed", "meter", "mode", "start", "section" };
        const StringArray* lists[] = { &speeds, &meters, &modes, &starts, &sections };
        for (int i = 0; i < 5; ++i)
        {
            combo[i].addItemList(*lists[i], 1);
            addAndMakeVisible(combo[i]);
            comboAt[i] = std::make_unique<State::ComboBoxAttachment>(a.params, cid[i], combo[i]);
        }
        const char* kid[] = { "length", "octaves", "gate", "strum", "shuffle", "strumms", "human" };
        for (int i = 0; i < 7; ++i)
        {
            knob[i].setSliderStyle(Slider::RotaryHorizontalVerticalDrag);
            knob[i].setTextBoxStyle(Slider::TextBoxRight, false, 34, 18);
            addAndMakeVisible(knob[i]);
            knobAt[i] = std::make_unique<State::SliderAttachment>(a.params, kid[i], knob[i]);
        }
        const char* names[] = { "Speed", "Meter", "Mode", "Length", "Octaves", "Gate", "Strum", "Shuffle", "Gtr Strum ms", "Humanize" };
        const char* order[] = { "Speed", "Meter", "Mode", "Hold Start", "Section" };
        for (int i = 0; i < 12; ++i)
        {
            labels[i].setText(i < 5 ? order[i] : names[i - 2], dontSendNotification);
            labels[i].setJustificationType(Justification::centred);
            addAndMakeVisible(labels[i]);
        }
        hold.setClickingTogglesState(true);
        holdAt = std::make_unique<State::ButtonAttachment>(a.params, "hold", hold);
        clear.onClick = [this] { for (int i = 0; i < STEPS; ++i) { if (roll.guitar()) a.gtr[i] = 0; else a.mask[i] = a.tie[i] = 0; } };
        logo = ImageCache::getFromMemory(BinaryData::logo_png, BinaryData::logo_pngSize);
        oneBar.onClick = [this]   // pattern length = one bar of the chosen meter
        {
            const int m = a.get("meter");
            knob[0].setValue(jlimit(1, STEPS, roundToInt(meterNum[m] * 4.0 / meterDen[m] / speedLen[a.get("speed")])), sendNotificationSync);
        };
        exp.onClick = [this] { file(true); };
        imp.onClick = [this] { file(false); };
        for (auto* c : std::initializer_list<Component*> { &hold, &clear, &oneBar, &imp, &exp, &roll }) addAndMakeVisible(c);
        setResizable(true, true);
        setResizeLimits(1000, 620, 1800, 1100);
        setSize(1100, 700);
    }
    ~Editor() override { setLookAndFeel(nullptr); }

    static File presetDir()
    {
        auto d = File::getSpecialLocation(File::userDocumentsDirectory).getChildFile("SAHRA ARP/Presets");
        d.createDirectory();
        return d;
    }
    void file(bool save)
    {
        chooser = std::make_unique<FileChooser>(save ? "Export preset" : "Import preset", presetDir(), "*.sahra");
        const int flags = save ? FileBrowserComponent::saveMode | FileBrowserComponent::warnAboutOverwriting
                               : FileBrowserComponent::openMode;
        chooser->launchAsync(flags | FileBrowserComponent::canSelectFiles, [this, save](const FileChooser& fc)
        {
            auto f = fc.getResult();
            if (f == File()) return;
            MemoryBlock data;
            if (save) { a.getStateInformation(data); f.withFileExtension("sahra").replaceWithData(data.getData(), data.getSize()); }
            else if (f.loadFileAsData(data)) a.setStateInformation(data.getData(), (int) data.getSize());
        });
    }
    void paint(Graphics& g) override
    {
        g.setGradientFill(ColourGradient(Colour(0xff3a3a3a), 0, 0, bg, 0, (float) getHeight(), false));
        g.fillAll();
        g.setColour(line); g.fillRoundedRectangle(8, 48, getWidth() - 16.0f, 160, 10);
        g.drawImageWithin(logo, 12, 5, 38, 38, RectanglePlacement::centred);
        g.setColour(text); g.setFont(22.0f);
        g.drawText("SAHRA ARP", 58, 8, 200, 32, Justification::centredLeft);
    }
    void resized() override
    {
        auto r = getLocalBounds().reduced(8);
        auto top = r.removeFromTop(30);
        for (auto* b : { &hold, &exp, &imp, &clear, &oneBar }) b->setBounds(top.removeFromRight(80).reduced(3));
        r.removeFromTop(10);
        auto bar = r.removeFromTop(60);
        for (int i = 0; i < 5; ++i)
        {
            auto cell = bar.removeFromLeft((getWidth() - 16) / 5).reduced(12, 2);
            labels[i].setBounds(cell.removeFromBottom(18));
            combo[i].setBounds(cell.reduced(0, 6));
        }
        auto knobs = r.removeFromTop(96);
        for (int i = 0; i < 7; ++i)
        {
            auto cell = knobs.removeFromLeft((getWidth() - 16) / 7).reduced(4, 2);
            labels[i + 5].setBounds(cell.removeFromBottom(18));
            knob[i].setBounds(cell);
        }
        roll.setBounds(r.withTrimmedTop(6));
    }
};

AudioProcessorEditor* Arp::createEditor() { return new Editor(*this); }
AudioProcessor* JUCE_CALLTYPE createPluginFilter() { return new Arp(); }
