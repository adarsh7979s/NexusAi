"""Create a sample multi-page PDF with substantial content for end-to-end testing."""
from pypdf import PdfWriter
from pypdf.generic import DictionaryObject, NameObject, NumberObject, ArrayObject, DecodedStreamObject

def create_sample_pdf(output_path: str):
    writer = PdfWriter()
    
    # Page 1: Financial Performance (detailed)
    writer.add_blank_page(width=612, height=792)
    p1_content = (
        "BT /F1 12 Tf 50 720 Td (NexusCorp Annual Report 2024 - Confidential Financial Overview) Tj ET "
        "BT /F1 10 Tf 50 690 Td (Executive Summary: NexusCorp achieved exceptional operational results in FY2024.) Tj ET "
        "BT /F1 10 Tf 50 670 Td (Total corporate revenue reached $450 million, representing a 28 percent year-over-year increase.) Tj ET "
        "BT /F1 10 Tf 50 650 Td (The Chief Executive Officer is Dr. Elena Rostova, who joined the firm in 2021.) Tj ET "
        "BT /F1 10 Tf 50 630 Td (Operating expenses were reduced by 12 percent due to widespread workflow automation initiatives.) Tj ET "
        "BT /F1 10 Tf 50 610 Td (The net profit margin reached 22.4 percent across all operational and enterprise software divisions.) Tj ET "
        "BT /F1 10 Tf 50 590 Td (North American enterprise sales contributed $220 million to the top line result.) Tj ET "
        "BT /F1 10 Tf 50 570 Td (European operations generated $160 million in revenue with strong enterprise recurring contracts.) Tj ET "
        "BT /F1 10 Tf 50 550 Td (Asia-Pacific regional revenue expanded by 45 percent to reach $70 million.) Tj ET "
        "BT /F1 10 Tf 50 530 Td (Research and development expenditure stood at $65 million, focused on proprietary local AI architectures.) Tj ET "
        "BT /F1 10 Tf 50 510 Td (The Board of Directors approved an inaugural stock dividend of $0.75 per common share.) Tj ET "
        "BT /F1 10 Tf 50 490 Td (Cash reserves at the conclusion of the fiscal fourth quarter totaled $180 million.) Tj ET "
        "BT /F1 10 Tf 50 470 Td (Debt obligations were lowered by $30 million following structured debt retirements.) Tj ET "
        "BT /F1 10 Tf 50 450 Td (Employee headcount grew to 1,420 full-time specialists globally.) Tj ET "
    )
    stream1 = DecodedStreamObject()
    stream1.set_data(p1_content.encode("latin-1"))
    writer.pages[0][NameObject("/Contents")] = stream1
    
    # Page 2: Product and Engineering Strategy (detailed)
    writer.add_blank_page(width=612, height=792)
    p2_content = (
        "BT /F1 12 Tf 50 720 Td (NexusCorp Strategy, Architecture, and Roadmap - Page 2) Tj ET "
        "BT /F1 10 Tf 50 690 Td (Product Launch: Project Orion, our enterprise agentic platform, officially launched in Q3.) Tj ET "
        "BT /F1 10 Tf 50 670 Td (Project Orion features autonomous workflow coordination and local LLM execution capabilities.) Tj ET "
        "BT /F1 10 Tf 50 650 Td (The primary engineering data center is located in Zurich, Switzerland, powered by hydroelectric energy.) Tj ET "
        "BT /F1 10 Tf 50 630 Td (A secondary disaster recovery data center operates in Reykjavik, Iceland.) Tj ET "
        "BT /F1 10 Tf 50 610 Td (Security certification ISO-27001 and SOC 2 Type II were officially renewed in October 2024.) Tj ET "
        "BT /F1 10 Tf 50 590 Td (The core AI model inference cluster utilizes NVIDIA RTX enterprise hardware acceleration.) Tj ET "
        "BT /F1 10 Tf 50 570 Td (Vector search latencies average under 15 milliseconds across 50 million embedded vectors.) Tj ET "
        "BT /F1 10 Tf 50 550 Td (The Chief Technology Officer is Marcus Vance, leading the distributed engineering organization.) Tj ET "
        "BT /F1 10 Tf 50 530 Td (Customer data privacy guarantee: Zero customer telemetry or document data is transmitted to third-party APIs.) Tj ET "
        "BT /F1 10 Tf 50 510 Td (Next quarter planned roadmap includes multi-agent graph orchestration and automated report synthesis.) Tj ET "
    )
    stream2 = DecodedStreamObject()
    stream2.set_data(p2_content.encode("latin-1"))
    writer.pages[1][NameObject("/Contents")] = stream2

    font_dict = DictionaryObject({
        NameObject("/Type"): NameObject("/Font"),
        NameObject("/Subtype"): NameObject("/Type1"),
        NameObject("/BaseFont"): NameObject("/Helvetica"),
    })
    resources = DictionaryObject({
        NameObject("/Font"): DictionaryObject({
            NameObject("/F1"): font_dict
        })
    })
    writer.pages[0][NameObject("/Resources")] = resources
    writer.pages[1][NameObject("/Resources")] = resources

    with open(output_path, "wb") as f:
        writer.write(f)

if __name__ == "__main__":
    create_sample_pdf("sample_nexuscorp_report.pdf")
    print("Created expanded sample_nexuscorp_report.pdf successfully")
