"""Professional Cyber Security Operations Center (SOC) stylesheet for FaceTruth AI."""

CYBER_QSS = """
QMainWindow, QWidget {
    background-color: #05080F;
    color: #E2E8F0;
    font-family: "Segoe UI", "Inter", sans-serif;
    font-size: 12px;
}

QLabel {
    background-color: transparent;
}

QFrame#Sidebar {
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #09101C, stop:1 #060A12);
    border-right: 1px solid #162338;
}

QFrame#TopBar {
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #0B1220, stop:1 #080D17);
    border-bottom: 1px solid #182740;
}

QFrame#CyberCard {
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #0C1526, stop:1 #080E1A);
    border: 1px solid #1C2E4B;
    border-radius: 10px;
}

QFrame#ViewportCard {
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #0A111F, stop:1 #060B15);
    border: 1px solid #1D314F;
    border-radius: 10px;
}

QFrame#EngineTelemetryBox {
    background-color: #070C16;
    border: 1px solid #172740;
    border-radius: 8px;
}

QFrame#KpiCard {
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #0C1526, stop:1 #080E1A);
    border: 1px solid #1C2E4B;
    border-radius: 8px;
}

QLabel#BrandTitle {
    font-size: 16px;
    font-weight: 900;
    color: #F8FAFC;
    letter-spacing: 1.4px;
}

QLabel#BrandTag {
    font-size: 9px;
    font-weight: 800;
    color: #00E5FF;
    letter-spacing: 1.8px;
}

QLabel#PageTitle {
    font-size: 15px;
    font-weight: 800;
    color: #F8FAFC;
    letter-spacing: 0.4px;
}

QLabel#SectionHdr {
    font-size: 10px;
    font-weight: 800;
    color: #64748B;
    letter-spacing: 1.4px;
}

QLabel#Muted {
    font-size: 11px;
    color: #8494AA;
}

QLabel#MonoPill {
    font-family: "Consolas", "Cascadia Mono", monospace;
    font-size: 11px;
    color: #94A3B8;
    background-color: #0C1524;
    border: 1px solid #1A2B45;
    border-radius: 6px;
    padding: 4px 10px;
}

QPushButton {
    background-color: #0F1828;
    color: #CBD5E1;
    border: 1px solid #1F314D;
    border-radius: 7px;
    padding: 6px 12px;
    font-weight: 700;
    font-size: 12px;
}

QPushButton:hover {
    background-color: #162339;
    border-color: #32507A;
    color: #F8FAFC;
}

QPushButton:disabled {
    background-color: #090E18;
    color: #3F4E66;
    border-color: #141E30;
}

QPushButton#CyberPrimary {
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #0284C7, stop:1 #0369A1);
    color: #FFFFFF;
    border: 1px solid #38BDF8;
    border-radius: 7px;
    padding: 7px 15px;
    font-weight: 700;
}

QPushButton#CyberPrimary:hover {
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #0EA5E9, stop:1 #0284C7);
    border-color: #7DD3FC;
}

QPushButton#CyberSuccess {
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #059669, stop:1 #047857);
    color: #FFFFFF;
    border: 1px solid #10B981;
    border-radius: 7px;
    padding: 7px 15px;
    font-weight: 700;
}

QPushButton#CyberSuccess:hover {
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #10B981, stop:1 #059669);
}

QPushButton#CyberDanger {
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #E11D48, stop:1 #BE123C);
    color: #FFFFFF;
    border: 1px solid #FB7185;
    border-radius: 7px;
    padding: 7px 15px;
    font-weight: 700;
}

QPushButton#CyberDanger:hover {
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #F43F5E, stop:1 #E11D48);
}

QPushButton#SidebarNav {
    background-color: transparent;
    border: 1px solid transparent;
    border-left: 3px solid transparent;
    border-radius: 7px;
    color: #8292A9;
    padding: 10px 12px;
    text-align: left;
    font-weight: 700;
    font-size: 12.5px;
}

QPushButton#SidebarNav:hover {
    background-color: #0E1728;
    color: #E2E8F0;
}

QPushButton#SidebarNav[active="true"] {
    background-color: #0C1C31;
    border: 1px solid #173459;
    border-left: 3px solid #00E5FF;
    color: #00E5FF;
}

QPushButton#LensPill {
    background-color: #080E18;
    border: 1px solid #1B2C46;
    border-radius: 6px;
    color: #8494AA;
    padding: 5px 11px;
    font-size: 11px;
    font-weight: 700;
}

QPushButton#LensPill:hover {
    color: #E2E8F0;
    border-color: #2D4870;
    background-color: #0E1829;
}

QPushButton#LensPill[active="true"] {
    background-color: #0A253F;
    border-color: #00E5FF;
    color: #00E5FF;
}

QComboBox {
    background-color: #0E1726;
    color: #E2E8F0;
    border: 1px solid #1E314D;
    border-radius: 7px;
    padding: 6px 10px;
    min-width: 105px;
    font-weight: 600;
}

QComboBox::drop-down {
    border: none;
    width: 22px;
}

QComboBox QAbstractItemView {
    background-color: #0B1220;
    color: #E2E8F0;
    border: 1px solid #1E314D;
    selection-background-color: #0F2D4A;
}

QCheckBox {
    color: #CBD5E1;
    spacing: 7px;
    font-weight: 600;
}

QTableWidget {
    background-color: #080D17;
    border: 1px solid #182740;
    border-radius: 9px;
    gridline-color: #131F33;
    selection-background-color: #0F2B46;
    alternate-background-color: #0A111D;
}

QTableWidget::item {
    padding: 6px 8px;
}

QHeaderView::section {
    background-color: #0D1525;
    color: #8494AA;
    border: none;
    border-bottom: 1px solid #1C2C46;
    padding: 8px 10px;
    font-weight: 800;
    font-size: 10.5px;
    letter-spacing: 0.8px;
}

QProgressBar {
    background-color: #080D17;
    border: 1px solid #182740;
    border-radius: 5px;
    height: 8px;
    text-align: center;
}

QProgressBar::chunk {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #0284C7, stop:1 #00E5FF);
    border-radius: 4px;
}

QMessageBox {
    background-color: #0A111E;
    color: #E2E8F0;
}
"""
